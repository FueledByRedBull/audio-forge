"""Qt Quick view of the main window.

Processing and shell controls consume shared state and Qt action notifications.
When the scene cannot start or stops rendering, the window shows an error screen.
"""

from __future__ import annotations

import logging
import os
from collections import deque
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import cache

from PySide6.QtCore import (
    Property,
    QCoreApplication,
    QEvent,
    QObject,
    QPointF,
    QRectF,
    Qt,
    QTimer,
    QUrl,
    Signal,
    Slot,
)
from PySide6.QtGui import (
    QDesktopServices,
    QGuiApplication,
    QKeySequence,
    QLinearGradient,
    QPainter,
    QPen,
    QPolygonF,
)
from PySide6.QtQml import qmlRegisterType, qmlRegisterUncreatableType
from PySide6.QtQuick import QQuickPaintedItem, QQuickWindow, QSGRendererInterface

from .announcements import announce
from .chain_presentation import ChainInputs, ChainLine, describe_chain
from . import platform_text
from .command_palette import SHORTCUT as PALETTE_SHORTCUT, CommandPalette, window_commands
from .components import Glyph
from .engine_session import Restarted, RestartFailed, Started, Stopped
from .desktop_integration import RENDERER_RELAUNCH_ENV, relaunch_with_software_rendering
from .control_specs import control_label
from .eq_controls import EQControl
from .eq_graph import ANALYSER_LEGEND, GRAPH_VIEWS, EQGraphGeometry
from .eq_hold_compare import EQHoldCompare
from .eq_quick_compare import EQComparisonItem
from .device_selection import VIRTUAL_OUTPUT_MARKERS
from .eq_quick_graph import EQGraphItem, EQGraphPreview
from .health import HEALTH_PEAK_WINDOW_SECONDS, advice_for
from .level_meter import GateLevelMeter, LevelMeter
from .overview_presentation import (
    NO_MIC_REASON,
    SOUND_SETTINGS_FAILED,
    SOUND_SETTINGS_LINE,
    SOUND_SETTINGS_URI,
    OverviewInputs,
    OverviewView,
    describe_overview,
    split_check,
)
from .quick_meter import QuickMeterItem
from .quick_scene import QML_DIR, load_scene, quick_theme
from .shell_specs import ACTION_SPECS, HEALTH_DECISION_KEYS, HEALTH_LAYOUT_KEYS
from .shell_state import ActionControl
from .noise_controls import NoiseControl
from .quick_error_screen import show_quick_error
from .processing_controls import SettingControl, GateText
from .theme import PALETTE, RADIUS_CONTROL, qcolor
from .v130_controls import V130ControlsState

# Level history behind the noise suppression trace: 6 seconds at 20 Hz.
TRACE_INTERVAL_MS = 50
AGE_INTERVAL_MS = 1000
TRACE_DURATION_S = 6.0
RIBBON_DURATION_S = 10.0
TRACE_POINTS = round(TRACE_DURATION_S * 1000 / TRACE_INTERVAL_MS)
# The Overview ribbon shows 10 seconds; the history keeps one sample more, the one it scrolls in.
RIBBON_POINTS = round(RIBBON_DURATION_S * 1000 / TRACE_INTERVAL_MS)
LEVEL_HISTORY = RIBBON_POINTS + 1
# A shown window with no scene graph after this many checks has no renderer.
RENDERER_CHECK_MS = 1000
RENDERER_CHECKS = 3
GATE_LEVEL_NAME = "Gate level"
GATE_LEVEL_TIP = (
    "The level the gate hears, with its threshold as a line. Drag along the bar to set the "
    "threshold while it is set by hand."
)
_LOG = logging.getLogger(__name__)


class LevelTrace(QQuickPaintedItem):
    """Input (muted) and output (accent) level over the last few seconds."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._points: list[list[float]] = []
        self.setAntialiasing(True)
        self.visibleChanged.connect(self.update)

    def _set_points(self, points: list) -> None:
        self._points = points
        if self.isVisible():
            self.update()

    points = Property(list, lambda self: self._points, _set_points)

    def paint(self, painter: QPainter) -> None:
        width, height = self.width(), self.height()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(qcolor(PALETTE.data_surface))
        painter.drawRoundedRect(self.boundingRect(), RADIUS_CONTROL, RADIUS_CONTROL)
        # Subtle horizontal dB reference lines (-12, -30, -48 dBFS) for real measurement context.
        grid_color = qcolor(PALETTE.border_strong, alpha=130)
        line_w = max(0.0, width - 4.0)
        for ref_db in (-12.0, -30.0, -48.0):
            ref_y = 4.0 + (height - 8.0) * (1.0 - _level_share(ref_db))
            painter.fillRect(QRectF(2.0, ref_y - 0.5, line_w, 1.0), grid_color)
        points = self._points[-TRACE_POINTS:]
        if not points:
            return
        first = TRACE_POINTS - len(points)
        in_pts = [
            QPointF(
                width * (first + index) / (TRACE_POINTS - 1),
                4.0 + (height - 8.0) * (1.0 - _level_share(point[0])),
            )
            for index, point in enumerate(points)
        ]
        out_pts = [
            QPointF(
                width * (first + index) / (TRACE_POINTS - 1),
                4.0 + (height - 8.0) * (1.0 - _level_share(point[1])),
            )
            for index, point in enumerate(points)
        ]
        # Shaded attenuation delta between input and suppressed output.
        if len(in_pts) >= 2:
            delta_poly = QPolygonF([*in_pts, *reversed(out_pts)])
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(qcolor(PALETTE.accent, alpha=72))
            painter.drawPolygon(delta_poly)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for line, (color, pts) in enumerate(((PALETTE.text_muted, in_pts), (PALETTE.accent, out_pts))):
            pen = QPen(qcolor(color), 1.5)
            if line == 1:
                # Output is dashed, so the two lines differ by more than colour; the legend's swatches match.
                pen.setStyle(Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.drawPolyline(pts)


def _level_share(db: float) -> float:
    """How far up a level sits on the LevelMeter dB scale, from 0 to 1."""
    return min(1.0, max(0.0, (db - LevelMeter.DB_MIN) / (LevelMeter.DB_MAX - LevelMeter.DB_MIN)))


class LevelRibbon(QQuickPaintedItem):
    """The last ten seconds of level, mirrored: the microphone above the centre line, what callers hear below.

    The item is one sample wider than the window it shows through; the scene slides
    it by that sample between updates, so it scrolls without a repaint per frame.
    """

    pointsChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._points: list[list[float]] = []
        self.setAntialiasing(True)
        self.visibleChanged.connect(self.update)

    def _set_points(self, points: list) -> None:
        self._points = points
        self.pointsChanged.emit()
        if self.isVisible():
            self.update()

    points = Property(list, lambda self: self._points, _set_points, notify=pointsChanged)

    def paint(self, painter: QPainter) -> None:
        width, height = self.width(), self.height()
        gap = 14.0
        lane_h = max(4.0, (height - gap) / 2.0)
        lanes = (
            (0.0, lane_h, PALETTE.signal_in, PALETTE.signal_in_fill, 0.44),
            (lane_h + gap, height, PALETTE.signal_out, PALETTE.signal_out, 0.34),
        )
        painter.setPen(QPen(qcolor(PALETTE.data_grid), 1))
        for _top, bottom, _stroke, _fill, _alpha in lanes:
            painter.drawLine(QPointF(0, bottom - 0.5), QPointF(width, bottom - 0.5))
        points = self._points[-LEVEL_HISTORY:]
        if len(points) < 2:
            return
        step = width / RIBBON_POINTS
        first = LEVEL_HISTORY - len(points)
        for line, (top, bottom, stroke, fill, alpha) in enumerate(lanes):
            reach = max(1.0, (bottom - top) - 3.0)
            baseline = bottom - 0.5
            tops = [
                QPointF(step * (first + index), baseline - reach * _level_share(point[line]))
                for index, point in enumerate(points)
            ]
            # Extend polygon edges slightly beyond clip bounds so vertical fill boundaries never show as a spike.
            left_x = tops[0].x() - 2.0 if first == 0 else tops[0].x()
            right_x = tops[-1].x() + 2.0
            fill_pts = [
                QPointF(left_x, baseline),
                QPointF(left_x, tops[0].y()),
                *tops,
                QPointF(right_x, tops[-1].y()),
                QPointF(right_x, baseline),
            ]
            grad = QLinearGradient(0.0, top, 0.0, baseline)
            grad.setColorAt(0.0, qcolor(fill, alpha=round(255 * alpha)))
            grad.setColorAt(1.0, qcolor(fill, alpha=round(255 * alpha * 0.16)))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(grad)
            painter.drawPolygon(QPolygonF(fill_pts))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(qcolor(stroke), 1.5))
            painter.drawPolyline([QPointF(left_x, tops[0].y()), *tops, QPointF(right_x, tops[-1].y())])


def _window_running(window) -> bool:
    # The session's own flag: the engine is not asked while it is mid-call.
    return bool(window.__dict__.get("_processing"))


def _backend_name(window, model: str) -> str:
    """The suppressor's short name: its menu label without the note in brackets."""
    labels = dict(window.noise_suppression_state.models)
    return labels.get(model, model).split(" (")[0]


def _last_voice_setup(results) -> datetime | None:
    times = []
    for result in results:
        if result.scope != "full_voice_setup":
            continue
        try:
            stamp = datetime.fromisoformat(result.created_at)
        except ValueError:
            continue
        times.append(stamp if stamp.tzinfo else stamp.replace(tzinfo=UTC))
    return max(times, default=None)


def overview_inputs(window) -> OverviewInputs:
    """What the Overview reads from the window, all of it main-thread state."""
    texts = window.shell_texts
    session = window.engine_session.view
    issues = [
        advice_for(texts[key].text) or texts[key].text
        for level in ("bad", "warn")
        for key in HEALTH_DECISION_KEYS + HEALTH_LAYOUT_KEYS
        if texts[key].state == level
    ]
    noise = window.noise_suppression_state.get_settings()
    input_name = window._device_name_from_identity(window._combo_device_identity(window.input_choice)) or ""
    output_name = window._device_name_from_identity(window._combo_device_identity(window.output_choice)) or ""
    return OverviewInputs(
        now=datetime.now(UTC),
        running=_window_running(window),
        no_mic=window.no_microphone(),
        restart_pending=session.busy is None and window._restart_pending(),
        failed_switch_device=window._failed_switch_device,
        device_bad=texts["callback_health_label"].state == "bad",
        device_advice=advice_for(texts["callback_health_label"].text),
        input_bad=texts["input_health_label"].state == "bad",
        input_advice=advice_for(texts["input_health_label"].text),
        muted=session.output_muted,
        mute_error=session.mute_error,
        mute_requested=session.mute_requested,
        issues=tuple(issues),
        mode=window._processing_mode(),
        backend=_backend_name(window, noise["model"]) if noise["enabled"] else "",
        output_peak_db=window.output_meter.recent_peak_db(HEALTH_PEAK_WINDOW_SECONDS),
        input_name=input_name,
        output_name=output_name,
        output_found=window.output_choice.count() > 0,
        output_virtual=any(marker in output_name.lower() for marker in VIRTUAL_OUTPUT_MARKERS),
        preset_name=window.configuration.identity.name or "Default",
        last_setup=_last_voice_setup(window.config.calibration_results),
    )


class OverviewState(QObject):
    """The Overview's status sentence and card, worked out again whenever what they read changes.

    Assistive technology hears the sentence once each time the state itself changes,
    after the tick that changed it has settled, never for a new reading of the same state.
    """

    changed = Signal()

    def __init__(self, parent: QObject, window, sources) -> None:
        super().__init__(parent)
        self._window = window
        # Replaceable, so a test never opens the real Settings app.
        self.open_url = lambda url: QDesktopServices.openUrl(QUrl(url))
        # "Remind me later" lasts until processing stops or starts again; nothing is saved.
        self._notice_dismissed = False
        self._settings_failed = False
        self._batch_depth = 0
        self._batch_dirty = False
        window.engine_session.changed.connect(self._on_session)
        self._view: OverviewView = describe_overview(overview_inputs(window))
        self._announced = self._view.state
        self._announce = QTimer(self)
        self._announce.setSingleShot(True)
        self._announce.setInterval(0)
        self._announce.timeout.connect(self._announce_state)
        for signal in sources:
            signal.connect(self.refresh)

    state = Property(str, lambda self: self._view.state, notify=changed)
    headline = Property(str, lambda self: self._view.headline, notify=changed)
    detail = Property(str, lambda self: self._view.detail, notify=changed)
    tone = Property(str, lambda self: self._view.tone, notify=changed)
    callersAffected = Property(bool, lambda self: self._view.callers_affected, notify=changed)
    offerRestart = Property(bool, lambda self: self._view.offer_restart, notify=changed)
    showClippingNotice = Property(
        bool, lambda self: self._view.show_clipping_notice and not self._notice_dismissed, notify=changed
    )
    # Only Windows has a Sound settings page to open.
    offerSoundSettings = Property(bool, lambda self: platform_text.IS_WINDOWS, notify=changed)
    soundSettingsLine = Property(str, lambda self: SOUND_SETTINGS_LINE, constant=True)
    soundSettingsFailure = Property(
        str, lambda self: SOUND_SETTINGS_FAILED if self._settings_failed else "", notify=changed
    )
    offerChooseMicrophone = Property(bool, lambda self: self._view.offer_choose_microphone, notify=changed)
    callersLine = Property(str, lambda self: self._view.callers_line, notify=changed)
    navLine = Property(str, lambda self: self._view.nav_line, notify=changed)
    ribbonCaption = Property(str, lambda self: self._view.ribbon_caption, notify=changed)
    recommendSetup = Property(bool, lambda self: self._view.recommend_setup, notify=changed)
    setupLine = Property(str, lambda self: self._view.setup_line, notify=changed)
    checksTitle = Property(str, lambda self: self._view.checks_title, notify=changed)
    # Each line whole, and split into its label and the device it names for the card.
    checks = Property(
        list,
        lambda self: [
            {"text": text, "kind": kind, "label": label, "detail": detail}
            for text, kind in self._view.checks
            for label, detail in (split_check(text),)
        ],
        notify=changed,
    )

    @Slot()
    def openSoundSettings(self) -> None:
        self._settings_failed = not self.open_url(SOUND_SETTINGS_URI)
        self.changed.emit()

    @Slot()
    def dismissNotice(self) -> None:
        self._notice_dismissed = True
        self.changed.emit()

    @Slot(object)
    def _on_session(self, session_view) -> None:
        # A recovery restart ends a stall or a lost device without a Start or Stop; a Voice Setup
        # lease belongs to the same run, so it does not.
        if isinstance(session_view.event, Started | Stopped | Restarted | RestartFailed) and (
            self._notice_dismissed or self._settings_failed
        ):
            self._notice_dismissed = False
            self._settings_failed = False
            self.changed.emit()

    @contextmanager
    def batch(self):
        """Coalesce repeated refresh requests within one health update into a single refresh."""
        self._batch_depth += 1
        try:
            yield
        finally:
            self._batch_depth -= 1
            if self._batch_depth == 0 and self._batch_dirty:
                self._batch_dirty = False
                self.refresh()

    @Slot()
    def refresh(self) -> None:
        if self._batch_depth > 0:
            self._batch_dirty = True
            return
        view = describe_overview(overview_inputs(self._window))
        if view != self._view:
            self._view = view
            self.changed.emit()
        if view.state != self._announced:
            self._announce.start()

    @Slot()
    def _announce_state(self) -> None:
        view = self._view
        if view.state == self._announced:
            return
        self._announced = view.state
        announce(self._window, f"{view.headline}. {view.detail}")


def chain_inputs(window) -> ChainInputs:
    meters = window.processing_meters

    def reduction(meter) -> float | None:
        return meter.gain_reduction_db if meter.measurement_available else None

    noise = window.noise_suppression_state.get_settings()
    gate = window.gate_state.get_settings()
    eq = window.eq_state.get_eq_settings()
    warmth = window.warmth_state.get_settings()
    return ChainInputs(
        running=_window_running(window),
        cleanup_mode=window.input_cleanup_mode_choice.currentText() or "Off",
        gate_enabled=bool(gate["enabled"]),
        gate_threshold_db=float(gate["threshold_db"]),
        suppression_enabled=bool(noise["enabled"]),
        backend=_backend_name(window, noise["model"]),
        strength=float(noise["strength"]),
        deesser_enabled=bool(window.deesser_state.get_settings()["enabled"]),
        deesser_reduction_db=reduction(meters.deesser_gr),
        eq_enabled=eq.enabled,
        eq_bands=sum(1 for band in eq.bands if band.enabled),
        compressor_enabled=bool(window.compressor_state.get_settings()["enabled"]),
        compressor_reduction_db=reduction(meters.compressor_gr),
        warmth_enabled=bool(warmth["enabled"]),
        warmth_drive_db=float(warmth["drive_db"]),
        warmth_mix=float(warmth["mix"]),
        limiter_enabled=bool(window.limiter_state.get_settings()["enabled"]),
        limiter_reduction_db=reduction(meters.limiter_gr),
    )


class ChainLines(QObject):
    """The state line and activity of each chain row, keyed as the rows are."""

    changed = Signal()

    def __init__(self, parent: QObject, window, sources) -> None:
        super().__init__(parent)
        self._window = window
        inputs = chain_inputs(window)
        self._inputs_key = self._display_key(inputs)
        self._lines: dict[str, ChainLine] = describe_chain(inputs)
        self._formatted_lines = self._format_lines(self._lines)
        for signal in sources:
            signal.connect(self.refresh)

    @staticmethod
    def _display_key(inputs: ChainInputs) -> tuple:
        def round_opt(value: float | None, digits: int = 1) -> float | None:
            return None if value is None else round(value, digits)

        return (
            inputs.running,
            inputs.cleanup_mode,
            inputs.gate_enabled,
            round(inputs.gate_threshold_db, 1),
            inputs.suppression_enabled,
            inputs.backend,
            round(inputs.strength, 2),
            inputs.deesser_enabled,
            round_opt(inputs.deesser_reduction_db, 1),
            inputs.eq_enabled,
            inputs.eq_bands,
            inputs.compressor_enabled,
            round_opt(inputs.compressor_reduction_db, 1),
            inputs.warmth_enabled,
            round(inputs.warmth_drive_db, 1),
            round(inputs.warmth_mix, 2),
            inputs.limiter_enabled,
            round_opt(inputs.limiter_reduction_db, 1),
        )

    @staticmethod
    def _format_lines(lines: dict[str, ChainLine]) -> dict[str, dict]:
        return {
            key: {"line": line.line, "activity": line.activity, "metered": line.metered}
            for key, line in lines.items()
        }

    lines = Property(dict, lambda self: self._formatted_lines, notify=changed)

    @Slot()
    def refresh(self) -> None:
        inputs = chain_inputs(self._window)
        key = self._display_key(inputs)
        if key == self._inputs_key:
            return
        self._inputs_key = key
        lines = describe_chain(inputs)
        if lines != self._lines:
            self._lines = lines
            self._formatted_lines = self._format_lines(lines)
            self.changed.emit()


class InspectorState(QObject):
    """Which stage the docked inspector shows, and whether it is open."""

    changed = Signal()

    def __init__(self, parent: QObject, keys: list[str]):
        super().__init__(parent)
        self._keys = frozenset(keys)
        self._key, self._shown = "", False

    # The key stays when the inspector closes, so the panel that fades out is the one that was open.
    stageKey = Property(str, lambda self: self._key, notify=changed)
    shown = Property(bool, lambda self: self._shown, notify=changed)

    @Slot(str)
    def show(self, key: str) -> None:
        if key in self._keys and (key, True) != (self._key, self._shown):
            self._key, self._shown = key, True
            self.changed.emit()

    @Slot()
    def close(self) -> None:
        if self._shown:
            self._shown = False
            self.changed.emit()


class QuickBridge(QObject):
    """Shared state and commands exposed to the QML scene."""

    def __init__(self, window):
        super().__init__(window)
        self._window = window
        try:
            self._model = self._build_model(window)
        except Exception:
            # Its controls are wired to shared state; none may outlive the failure.
            self.deleteLater()
            raise
        self._levels: deque[list[float]] = deque(maxlen=LEVEL_HISTORY)
        self._trace_timer = QTimer(self)
        self._trace_timer.setInterval(TRACE_INTERVAL_MS)
        self._trace_timer.timeout.connect(self._sample_levels)
        self._trace_timer.timeout.connect(self._sample_gate)
        self._trace_timer.timeout.connect(self._sample_eq_dynamic)
        # The age beside Undo counts whole seconds; like the meters, it runs only while the window shows.
        self._age_timer = QTimer(self)
        self._age_timer.setInterval(AGE_INTERVAL_MS)
        self._age_timer.timeout.connect(self._on_age_tick)
        self._idle_v130_tick_counter = 0
        # A readout, not an animation: reduced motion keeps it. Like the meters, it
        # runs only while the window shows.
        window.installEventFilter(self)
        page = getattr(window, "shell_page", None)
        if page is not None and hasattr(page, "selected"):
            page.selected.connect(self._on_page_selected)
        inspector = self._model.get("inspector")
        if inspector is not None and hasattr(inspector, "changed"):
            inspector.changed.connect(self._sync_trace_timer)
        session = getattr(window, "engine_session", None)
        if session is not None and hasattr(session, "changed"):
            session.changed.connect(self._sync_trace_timer)
        self._sync_trace_timer()
        app = QGuiApplication.instance()
        if isinstance(app, QGuiApplication):
            app.focusWindowChanged.connect(self.focusedChanged)

    model = Property(dict, lambda self: self._model, constant=True)

    focusedChanged = Signal()
    # The window itself has the keyboard, not a dialog over it. A QML window shortcut also fires
    # while a transient child window is active, which a dialog's keys must never reach.
    focused = Property(
        bool, lambda self: QGuiApplication.focusWindow() is self._window, notify=focusedChanged,
    )

    def release(self) -> None:
        """Release scene adapters when the scene is dropped."""

        # Nothing is left to let go of a hold the scene began.
        self._window.eq_state.release_original()
        v130 = self._model.get("v130") if hasattr(self, "_model") else None
        if v130 is not None and hasattr(v130, "stopVerifyPlayback"):
            v130.stopVerifyPlayback()
        # The compact window shows this scene's proxies too.
        self._window.close_compact_window()
        self.deleteLater()

    @Slot()
    def drop_scene(self) -> None:
        self._window.setSource(QUrl())

    levelsChanged = Signal()
    levels = Property(list, lambda self: list(self._levels), notify=levelsChanged)

    def _audio_or_apo_live(self) -> bool:
        window = self._window
        processor = getattr(window, "processor", None)
        if processor is not None:
            is_running = getattr(processor, "is_running", None)
            if callable(is_running):
                try:
                    if is_running():
                        return True
                except (AttributeError, OSError, RuntimeError):
                    pass
        is_apo_live = getattr(window, "_is_direct_apo_live", None)
        if callable(is_apo_live):
            try:
                if is_apo_live():
                    return True
            except Exception:
                pass
        for meter_name in ("input_meter", "output_meter"):
            meter = getattr(window, meter_name, None)
            if meter is not None and getattr(meter, "measurement_available", False):
                return True
        return False

    def _needs_trace_timer(self) -> bool:
        window = self._window
        if not (window.isVisible() and not window.isMinimized()):
            return False
        page = getattr(window, "shell_page", None)
        overview_index = getattr(window, "OVERVIEW_PAGE_INDEX", 0)
        eq_index = getattr(window, "EQUALIZER_PAGE_INDEX", 1)
        if page is None:
            current_index = overview_index
        else:
            current_index = getattr(page, "currentIndex", overview_index)
            if callable(current_index):
                current_index = current_index()
        if current_index in (overview_index, eq_index):
            return True
        inspector = self._model.get("inspector") if hasattr(self, "_model") else None
        return bool(inspector is not None and inspector.shown and inspector.stageKey == "gate")

    @Slot()
    def _on_page_selected(self) -> None:
        v130 = self._model.get("v130") if hasattr(self, "_model") else None
        if v130 is not None and hasattr(v130, "refresh"):
            v130.refresh()
        self._sync_trace_timer()

    @Slot()
    def _on_age_tick(self) -> None:
        window = self._window
        history_chip = getattr(window, "history_chip", None)
        if history_chip is not None and hasattr(history_chip, "refresh"):
            history_chip.refresh()
        v130 = self._model.get("v130") if hasattr(self, "_model") else None
        if v130 is None or not hasattr(v130, "refresh"):
            return
        cfg = getattr(window, "config", None)
        direct_apo = str(getattr(cfg, "processing_transport", "virtual_cable")) == "direct_apo"
        busy = bool(
            getattr(v130, "_apo_action_busy", False)
            or getattr(v130, "_verify_busy", False)
            or getattr(v130, "_apo_alive", False)
        )
        if direct_apo or busy or self._audio_or_apo_live():
            self._idle_v130_tick_counter = 0
            v130.refresh()
            return
        # When completely stopped in Virtual Cable mode, avoid 1 Hz idle polling;
        # page switches and user actions refresh immediately, and Settings/Health
        # gently refresh every 4 seconds.
        page = getattr(window, "shell_page", None)
        current_index = page.currentIndex() if page is not None and callable(getattr(page, "currentIndex", None)) else 0
        settings_idx = getattr(window, "SETTINGS_PAGE_INDEX", 2)
        health_idx = getattr(window, "HEALTH_PAGE_INDEX", 1)
        if current_index in (settings_idx, health_idx):
            self._idle_v130_tick_counter += 1
            if self._idle_v130_tick_counter >= 4:
                self._idle_v130_tick_counter = 0
                v130.refresh()

    @Slot()
    def _sync_trace_timer(self) -> None:
        window = self._window
        shown = window.isVisible() and not window.isMinimized()
        if self._needs_trace_timer():
            target_interval = (
                TRACE_INTERVAL_MS
                if (self._audio_or_apo_live() or self._levels)
                else 500
            )
            if self._trace_timer.interval() != target_interval:
                self._trace_timer.setInterval(target_interval)
            if not self._trace_timer.isActive():
                self._trace_timer.start()
        else:
            self._trace_timer.stop()
        if shown:
            if not self._age_timer.isActive():
                self._age_timer.start()
        else:
            self._age_timer.stop()

    def eventFilter(self, watched, event) -> bool:
        kind = event.type()
        if kind == QEvent.Type.Hide:
            # Also sent while the window is destroyed, when it can no longer be asked.
            self._trace_timer.stop()
            self._age_timer.stop()
        elif kind in (QEvent.Type.Show, QEvent.Type.WindowStateChange):
            self._sync_trace_timer()
        return False

    @Slot()
    def _sample_levels(self) -> None:
        """Record input and output level while the Overview page is visible."""

        window = self._window
        meters = (window.input_meter, window.output_meter)
        page = getattr(window, "shell_page", None)
        overview_index = getattr(window, "OVERVIEW_PAGE_INDEX", 0)
        if page is None:
            on_overview = True
        else:
            current_index = getattr(page, "currentIndex", overview_index)
            if callable(current_index):
                current_index = current_index()
            on_overview = current_index == overview_index
        live = (
            window.isVisible()
            and not window.isMinimized()
            and on_overview
            and all(meter.measurement_available for meter in meters)
        )
        if live:
            self._levels.append([float(meter.rms_db) for meter in meters])
        elif self._levels and not any(m.measurement_available for m in meters):
            self._levels.clear()
        else:
            return
        self.levelsChanged.emit()

    @Slot()
    def _render_gate_line(self) -> None:
        gate_state = self._window.gate_state
        self._gate_meter.set_threshold(gate_state.level_threshold_db())
        self._gate_meter.set_enabled(bool(gate_state.get_settings()["enabled"]))

    @Slot()
    def _sample_gate(self) -> None:
        """Read the gate's detector level and gain while its inspector shows; nothing while the input has no level."""
        inspector = self._model["inspector"]
        if not (inspector.shown and inspector.stageKey == "gate"):
            return
        # A tracked threshold follows the noise floor; refreshed here, only while it is on screen.
        self._render_gate_line()
        level = gain = None
        if self._window.input_meter.measurement_available:
            processor = self._window.processor
            try:
                level = float(processor.get_gate_detector_db())
                gain = float(processor.get_gate_gain_db())
            except (OSError, RuntimeError, TypeError, ValueError, OverflowError):
                level = gain = None
        self._gate_meter.set_reading(level, gain)

    @Slot()
    def _sample_eq_dynamic(self) -> None:
        """Poll per-band dynamic EQ gains while Overview or EQ shows and dynamic EQ is running."""
        window = self._window
        eq_state = window.eq_state
        graph_model = self._model["eq"]["curve"]
        is_running = getattr(window.processor, "is_running", None)
        running = bool(is_running()) if callable(is_running) else False
        if not eq_state.has_dynamic_bands or not running:
            if any(graph_model.dynamic_gains_db):
                graph_model.set_dynamic_gains(None)
            return
        page = getattr(window, "shell_page", None)
        overview_index = getattr(window, "OVERVIEW_PAGE_INDEX", 0)
        eq_index = getattr(window, "EQUALIZER_PAGE_INDEX", 1)
        if page is not None:
            current_index = getattr(page, "currentIndex", eq_index)
            if callable(current_index):
                current_index = current_index()
            if current_index not in (overview_index, eq_index):
                return
        getter = getattr(window.processor, "get_eq_dynamic_gains_db", None)
        if not callable(getter):
            return
        try:
            gains = getter()
        except (OSError, RuntimeError, TypeError, ValueError, OverflowError):
            gains = None
        graph_model.set_dynamic_gains(gains)

    @Slot(int)
    def stepBand(self, direction: int) -> None:
        self._window.eq_state.step_band(direction)

    @Slot()
    def tameProximityMud(self) -> None:
        self._window.eq_state.apply_proximity_mud_tamer()

    @Slot()
    def resetDrops(self) -> None:
        self._window._reset_dropped_samples()

    @Slot()
    def exportDiagnostics(self) -> None:
        self._window._export_diagnostics()

    def _row(self, kind: str, proxy, label: str = "") -> dict:
        return {"kind": kind, "label": label, "proxy": proxy}

    @staticmethod
    def keycaps(shortcut: QKeySequence | str) -> list[str]:
        """A shortcut's keys as their caps read; Return is labelled Enter, as on the key."""
        text = QKeySequence(shortcut).toString(QKeySequence.SequenceFormat.PortableText)
        return ["Enter" if key == "Return" else key for key in text.split("+")]

    def _build_model(self, w) -> dict:
        row = self._row
        def text(name: str):
            return w.shell_texts[name]

        def action(name: str):
            spec = ACTION_SPECS[name]
            command = getattr(w, name + "_action")
            return ActionControl(
                command, self, name=spec.name, locked_tip=spec.locked_tip, menu=w.action_menus.get(name),
            )

        def menu(target, label: str):
            # ActionMenu/QAction are the shared command owners.
            return ActionControl(target.menuAction(), self, name=label, text=label, menu=target)

        def control(section: str, key: str) -> SettingControl:
            return SettingControl(getattr(w, section + "_state"), section, key, self)

        def state_field(section: str, key: str, *, slider: bool = False) -> dict:
            return {
                "kind": "field" if slider else "number", "label": control_label(section, key),
                "proxy": control(section, key), "display": None,
            }

        def state_row(section: str, kind: str, key: str) -> dict:
            return {"kind": kind, "label": control_label(section, key), "proxy": control(section, key)}

        def gate_text(key: str) -> dict:
            return {"kind": "text", "label": "", "proxy": GateText(w.gate_state, key, self)}

        def health(title: str, name: str) -> dict:
            return {"title": title, "proxy": text(name)}
        meters = w.processing_meters
        eq = w.eq_presentation

        gate_meter = self._gate_meter = GateLevelMeter(GATE_LEVEL_NAME, GATE_LEVEL_TIP, parent=self)
        # Bound slots of this bridge, so they let go of the gate state when the scene drops it.
        w.gate_state.changed.connect(self._render_gate_line)
        self._render_gate_line()

        strength = NoiseControl(w.noise_suppression_state, "strength", self)
        attenuation = NoiseControl(w.noise_suppression_state, "attenuation_limit_db", self)
        stages = [
            {
                "trace": True, "alert": text("backend_diag_label"),
                "key": "suppression", "title": "NOISE SUPPRESSION", "name": "Noise suppression", "menu": None,
                "help": (
                    "Removes steady background noise such as fans and hum. The "
                    "backend choice affects cleanup quality, CPU use and latency. "
                    "Packaged builds use bundled, integrity-checked model files."
                ),
                "toggle": NoiseControl(w.noise_suppression_state, "enabled", self),
                "rows": [
                    {
                        "kind": "combo", "label": "Backend",
                        "proxy": NoiseControl(w.noise_suppression_state, "model", self, w._on_model_changed),
                    },
                    {"kind": "field", "label": "Strength", "proxy": strength, "display": strength},
                    {"kind": "field", "label": control_label("rnnoise", "attenuation_limit_db"), "proxy": attenuation, "display": attenuation},
                    {"kind": "text", "label": "", "proxy": NoiseControl(w.noise_suppression_state, "latency", self)},
                ],
                "advanced": [],
            },
            {
                "trace": False, "alert": None, "key": "gate", "title": "NOISE GATE", "name": "Noise gate", "menu": None,
                "help": (
                    "Reduces gain when the signal falls below the threshold, so "
                    "background noise drops out during silence. Range sets how much "
                    "it attenuates (12–18 dB for gentle downward expansion, 36 dB for "
                    "a tight gate), with hysteresis and a smoothed envelope to avoid chatter."
                ),
                "toggle": control("gate", "enabled"),
                "rows": [
                    state_field("gate", "threshold_db", slider=True),
                    state_field("gate", "range_db", slider=True),
                    state_row("gate", "toggle", "auto_threshold_enabled"),
                    gate_text("threshold_status"),
                    {
                        "kind": "gateMeter", "label": "Level", "proxy": gate_meter, "lead": True,
                        "threshold": control("gate", "threshold_db"),
                    },
                ],
                "advanced": [
                    state_field("gate", "attack_ms"),
                    state_field("gate", "release_ms"),
                    state_row("gate", "combo", "gate_mode"),
                    state_field("gate", "vad_threshold", slider=True),
                    state_field("gate", "vad_hold_time_ms"),
                    state_field("gate", "vad_pre_gain", slider=True),
                    state_field("gate", "gate_margin_db", slider=True),
                    gate_text("noise_floor"),
                    row("meter", meters.confidence, "Confidence"),
                    gate_text("vad_info"),
                ],
            },
            {
                "trace": False, "alert": None, "key": "deesser", "title": "DE-ESSER", "name": "De-esser", "menu": None,
                "help": (
                    "Reduces harsh sibilance (s, sh, t). Auto mode tracks the "
                    "balance between sibilance and voice and adjusts the reduction "
                    "as you speak."
                ),
                "toggle": control("deesser", "enabled"),
                "rows": [
                    state_row("deesser", "toggle", "auto_enabled"),
                    row("text", text("deesser_auto_hint")),
                    state_field("deesser", "auto_amount", slider=True),
                    row("meter", meters.deesser_gr, "Reduction"),
                ],
                "advanced": [
                    state_field("deesser", "low_cut_hz", slider=True),
                    state_field("deesser", "high_cut_hz", slider=True),
                    state_field("deesser", "threshold_db", slider=True),
                    state_field("deesser", "ratio", slider=True),
                    state_field("deesser", "attack_ms"),
                    state_field("deesser", "release_ms"),
                    state_field("deesser", "max_reduction_db", slider=True),
                ],
            },
            {
                "trace": False, "alert": None, "key": "compressor", "title": "COMPRESSOR", "name": "Compressor", "menu": None,
                "help": (
                    "Evens out your level by turning down the loudest moments. "
                    "Threshold sets where it starts working; ratio sets how hard."
                ),
                "toggle": control("compressor", "enabled"),
                "rows": [
                    state_field("compressor", "threshold_db", slider=True),
                    state_field("compressor", "ratio", slider=True),
                    # Shown first and taller than the other meters, so the effect of the
                    # threshold and ratio is in view while they move.
                    {**row("meter", meters.compressor_gr, "Reduction"), "lead": True, "height": 26},
                ],
                "advanced": [
                    state_field("compressor", "attack_ms"),
                    state_field("compressor", "release_ms"),
                    state_field("compressor", "makeup_gain_db", slider=True),
                    state_row("compressor", "toggle", "adaptive_release"),
                    state_field("compressor", "base_release_ms"),
                    row("text", meters.text_states["current_release"], "Current release"),
                    state_row("compressor", "toggle", "sidechain_highpass_enabled"),
                    state_row("compressor", "toggle", "auto_makeup_enabled"),
                    state_field("compressor", "target_lufs"),
                    row("text", meters.text_states["current_lufs"], "Current LUFS"),
                    row("text", meters.text_states["current_makeup_gain"], "Auto gain"),
                ],
            },
            {
                "trace": False,
                "alert": None,
                "key": "warmth",
                "title": "WARMTH",
                "name": "Warmth",
                "help": (
                    "Adds subtle tube and console harmonics using 2x oversampled "
                    "antiderivative anti-aliasing (ADAA1). Drive controls saturation "
                    "depth, Character shifts from odd toward even harmonics, and Mix "
                    "blends phase-aligned wet and dry signal."
                ),
                "toggle": SettingControl(w.warmth_state, "warmth", "enabled", self),
                "menu": None,
                "rows": [
                    state_field("warmth", "drive_db", slider=True),
                    state_field("warmth", "character", slider=True),
                    state_field("warmth", "mix", slider=True),
                ],
                "readout": None,
                "advanced": [],
            },
            {
                "trace": False,
                "alert": None,
                "key": "limiter",
                "title": "LIMITER",
                "name": "Limiter",
                "help": (
                    "A safety net that stops the output from going above the "
                    "ceiling. It looks ahead 0.5 ms and ramps its gain down before "
                    "transients reach the output."
                ),
                "toggle": SettingControl(w.limiter_state, "limiter", "enabled", self),
                "menu": None,
                "rows": [state_field("limiter", "ceiling_db", slider=True)],
                "readout": text("output_health_label"),
                "advanced": [
                    state_row("limiter", "toggle", "careful_output_enabled"),
                    state_field("limiter", "release_ms"),
                ],
            },
        ]

        bands = [
            {key: EQControl(w.eq_state, key, index, self) for key in (
                "frequencyLabel", "enabled", "type", "gain", "gainLabel", "frequency", "q", "slope", "hint",
                "dynamicEnabled", "dynamicThreshold", "dynamicRange", "dynamicAttack", "dynamicRelease",
            )}
            for index in range(10)
        ]

        settings_cards = w.shell_settings_cards
        eq_toggle = EQControl(w.eq_state, "enabled", None, self)

        # Input cleanup always runs, so its inspector holds the Settings pickers and no switch.
        cleanup = {
            "key": "cleanup", "name": "Input cleanup", "toggle": None, "trace": False, "alert": None,
            "help": "", "readout": None, "advanced": [],
            "rows": [
                row("combo", w.input_cleanup_mode_choice, "Cleanup"),
                row("combo", w.input_channel_mode_choice, "Input mode"),
            ],
        }

        def chain_row(name: str, line: str, toggle=None, *, card=None, page: int = -1) -> dict:
            # A row opens its page, or else the inspector of its card; ``line`` keys its state line.
            return {
                "name": name, "toggle": toggle, "card": card, "key": card["key"] if card else "",
                "page": page, "line": line,
            }

        by_key = {stage["key"]: stage for stage in stages}

        def stage_row(key: str) -> dict:
            return chain_row(by_key[key]["name"], key, by_key[key]["toggle"], card=by_key[key])

        # In signal order, which is not the order of the stages above.
        chain = [
            chain_row("Input cleanup", "cleanup", card=cleanup),
            stage_row("gate"),
            stage_row("suppression"),
            stage_row("deesser"),
            chain_row("Equalizer", "eq", eq_toggle, page=w.EQUALIZER_PAGE_INDEX),
            stage_row("compressor"),
            stage_row("warmth"),
            stage_row("limiter"),
        ]
        meters_changed = [meter.changed for meter in (meters.compressor_gr, meters.deesser_gr, meters.limiter_gr)]
        # The window handles a session event first; connected after it, these read the result.
        session_changed = [
            w.engine_session.changed, w.start_btn_action.changed, w.stop_btn_action.changed,
            text("transmission_status_label").changed,
        ]
        chain_lines = ChainLines(self, w, [
            *meters_changed, *session_changed, w.input_cleanup_mode_choice.changed,
            *(state.changed for state in (
                w.gate_state, w.noise_suppression_state, w.deesser_state, w.eq_state,
                w.compressor_state, w.warmth_state, w.limiter_state,
            )),
        ])
        overview = OverviewState(self, w, [
            *session_changed, w.input_choice.changed, w.output_choice.changed,
            w.processing_mode_choice.changed, w.noise_suppression_state.changed,
            *(text(key).changed for key in (
                *HEALTH_DECISION_KEYS, *HEALTH_LAYOUT_KEYS, "health_summary_label",
                "route_status_label", "preset_status_label", "calibration_status_label",
            )),
        ])
        v130 = V130ControlsState(self, w)
        w.engine_session.changed.connect(v130.refresh)
        text("transmission_status_label").changed.connect(v130.refresh)
        # Connected after the window's and the Overview's handlers, so it reads the state they left.
        compare = EQHoldCompare(self, w.eq_state, overview, w)
        w.engine_session.changed.connect(compare.session_changed)
        w.installEventFilter(compare)
        inspector = InspectorState(self, [row["key"] for row in chain if row["card"]])
        top = {
            "input": w.input_choice,
            "output": w.output_choice,
            "refresh": action("refresh_btn"),
            "mode": w.processing_mode_choice,
            "mute": action("user_mute_checkbox"),
            "start": action("start_btn"),
            "stop": action("stop_btn"),
            "restart": action("restart_audio_btn"),
            "chooseMicrophone": action("choose_microphone_btn"),
            "latency": text("latency_readout_label"),
        }
        presets = {
            "status": text("preset_status_label"),
            "menu": menu(w.presets_menu, "Presets"),
            "undo": action("_undo_auto_eq_button"),
            "redo": action("redo_button"),
            "history": w.history_chip,
            "testSound": action("test_sound_button"),
            "autoEq": action("auto_eq_button"),
            "voiceSetup": action("auto_voice_setup_button"),
            "compactWindow": ActionControl(w.compact_window_action, self),
        }
        preset_actions = [ActionControl(item, self) for item in w.builtin_presets_menu.actions()]
        commands = window_commands(
            top=top, presets=presets, chain=chain, stages=by_key, preset_actions=preset_actions,
        )
        palette = CommandPalette(self, w, commands, [
            *(top[key].changed for key in ("start", "stop", "mute")),
            *(presets[key].changed for key in ("testSound", "voiceSetup")),
            *(row["toggle"].changed for row in chain if row["toggle"] is not None),
            *(command.setting.changed for command in commands if command.setting is not None),
            *(proxy.changed for proxy in preset_actions),
        ])
        # Another page has no inspector beside it.
        w.shell_page.selected.connect(inspector.close)

        return {
            "theme": quick_theme(),
            "glyphs": {
                "mic": Glyph.MICROPHONE,
                "speaker": Glyph.SPEAKER,
                "health": Glyph.HEALTH,
                "settings": Glyph.SETTINGS,
                "more": Glyph.MORE,
                "help": Glyph.HELP,
                "previous": Glyph.PREVIOUS,
                "next": Glyph.NEXT,
                "expand": Glyph.EXPAND,
                "refresh": Glyph.REFRESH,
                "undo": Glyph.UNDO,
                "redo": Glyph.REDO,
            },
            "page": w.shell_page,
            "healthPage": w.HEALTH_PAGE_INDEX,
            "settingsPage": w.SETTINGS_PAGE_INDEX,
            "equalizerPage": w.EQUALIZER_PAGE_INDEX,
            "inspector": inspector,
            "overview": overview,
            "v130": v130,
            "startBlockedReason": NO_MIC_REASON,
            "ribbonPoints": RIBBON_POINTS,
            "levelIntervalMs": TRACE_INTERVAL_MS,
            "banners": [
                text("device_warning_banner"),
                text("config_warning_banner"),
            ],
            "top": top,
            "sidebar": {
                "chain": chain,
                "lines": chain_lines,
                "measureLatency": ActionControl(
                    w.latency_calibration_action, self, text="Measure latency",
                ),
            },
            "presets": presets,
            "monitor": {
                "toggle": ActionControl(w.monitor_toggle_action, self, name="Listen to myself"),
                "device": w.monitor_choice,
                "volume": w.monitor_volume_state,
                "status": w.monitor_status_text,
            },
            "palette": palette,
            "eq": {
                "trace": False, "alert": None, "title": "EQUALIZER",
                "help": (
                    "The curve shows correction (dashed) plus tone and the fixed input filter (dotted); "
                    "adaptive input cleanup follows the signal and is not drawn. Handles edit tone only. "
                    "Drag a handle to edit frequency and gain. Notch and pass filters "
                    "move horizontally only. Use [ and ] plus arrow keys for keyboard editing; "
                    "Delete resets the selected band."
                ),
                "toggle": eq_toggle,
                "menu": menu(eq.options_menu, "Equalizer options"), "rows": [], "advanced": [],
                # Asks the page for the help above, from the options menu.
                "helpSource": eq,
                "curve": eq.graph_model,
                "layers": EQControl(w.eq_state, "layers", None, self),
                "diagnostics": EQControl(w.eq_state, "diagnostics", None, self),
                "band": EQControl(w.eq_state, "band", None, self),
                "bands": bands,
                "compare": compare,
                # The height of the named regions drawn across the top of the graph.
                "regionStrip": EQGraphGeometry.REGION_STRIP_HEIGHT,
                # What the graph can show, each with its legend: the lines that view draws,
                # named in words beside a sample of each.
                "views": [
                    {
                        "key": view.key, "text": view.text, "tip": view.tip, "bands": view.bands,
                        "legend": [{"text": text, "lineStyle": style} for text, style in view.legend],
                    }
                    for view in GRAPH_VIEWS
                ],
                # Drawn behind every view while the stream runs; the page adds it to the view's legend.
                "analyserLegend": ANALYSER_LEGEND,
            },
            "stages": stages,
            # The row of window shortcuts on the Overview, read from the actions themselves.
            "shortcuts": [
                {"keys": self.keycaps(w.start_menu_action.shortcut()), "action": "Start"},
                {"keys": self.keycaps(w.stop_menu_action.shortcut()), "action": "Stop"},
                {"keys": self.keycaps(w.user_mute_checkbox_action.shortcut()), "action": "Mute"},
                {"keys": self.keycaps(PALETTE_SHORTCUT), "action": "Search"},
            ],
            # The window's keyboard shortcuts, as the scene's Shortcuts run them; the palette's
            # is its own, so it goes with the scene.
            "keys": [
                ActionControl(command, self) for command in (*w.window_actions, palette.action)
            ],
            "meters": [w.input_meter, w.output_meter],
            "status": {
                "message": w.status_message,
                "calibration": text("calibration_status_label"),
                "health": text("health_summary_label"),
            },
            "health": {
                "advice": text("health_advice_label"),
                "route": text("route_status_label"),
                "signal": [
                    health("Input", "input_health_label"),
                    health("Output", "output_health_label"),
                    health("Gate", "gate_health_label"),
                ],
                "stream": [
                    health("Backend", "backend_diag_label"),
                    health("Device activity", "callback_health_label"),
                    health("Dropouts", "underrun_health_label"),
                    health("Latency", "latency_label"),
                    health("Buffer", "buffer_label"),
                    health("Drops", "dropped_label"),
                    health("Recovery", "recovery_diag_label"),
                ],
            },
            "settings": {
                "input": [
                    row("combo", w.input_channel_mode_choice, "Input mode"),
                    row("combo", w.input_cleanup_mode_choice, "Cleanup"),
                ],
                "cards": settings_cards,
            },
        }


_GRAPHICS_APIS = {
    QSGRendererInterface.GraphicsApi.Software: "software",
    QSGRendererInterface.GraphicsApi.OpenGL: "opengl",
    QSGRendererInterface.GraphicsApi.Direct3D11: "direct3d11",
    QSGRendererInterface.GraphicsApi.Vulkan: "vulkan",
    QSGRendererInterface.GraphicsApi.Null: "null",
}


def graphics_api(window) -> str:
    """The graphics backend of the window's live scene, as a fixed lowercase word."""

    interface = window.rendererInterface() if isinstance(window, QQuickWindow) else None
    api = "unknown" if interface is None else _GRAPHICS_APIS.get(interface.graphicsApi(), "unknown")
    return "software_after_failure" if api == "software" and os.environ.get(RENDERER_RELAUNCH_ENV) else api


@cache
def register_qml_types() -> None:
    """Register the scene's Python types with QML; Qt keeps every registration for the process."""

    qmlRegisterType(EQGraphItem, "AudioForge", 1, 0, "EQGraphItem")  # type: ignore[call-overload]
    qmlRegisterType(EQComparisonItem, "AudioForge", 1, 0, "EQComparisonItem")  # type: ignore[call-overload]
    qmlRegisterType(QuickMeterItem, "AudioForge", 1, 0, "QuickMeterItem")  # type: ignore[call-overload]
    qmlRegisterType(LevelTrace, "AudioForge", 1, 0, "LevelTrace")  # type: ignore[call-overload]
    qmlRegisterType(LevelRibbon, "AudioForge", 1, 0, "LevelRibbon")  # type: ignore[call-overload]
    qmlRegisterType(EQGraphPreview, "AudioForge", 1, 0, "EQGraphPreview")  # type: ignore[call-overload]
    qmlRegisterUncreatableType(QuickBridge, "AudioForge", 1, 0, "QuickBridge", "The window creates it")  # type: ignore[call-overload]


def install_quick_shell(window) -> None:
    """Load the QML scene into the window, or show the error screen if it cannot start."""

    register_qml_types()
    try:
        bridge = QuickBridge(window)
    except Exception as error:
        _LOG.exception("Qt Quick view could not be prepared")
        show_quick_error(window, "bridge_failed", f"{type(error).__name__}: {error}")
        return
    reason = load_scene(window, QML_DIR / "Main.qml", bridge._model["theme"], {"ui": bridge}, name="Main window content")
    if reason is not None:
        _LOG.error("Qt Quick view failed to load: %s", reason)
        window.setSource(QUrl())
        bridge.release()
        show_quick_error(window, "qml_not_ready", reason)
        return

    window.quick_bridge = bridge
    # Every text field of the scene is inside the window, so the palette's shortcut is kept here.
    window.installEventFilter(bridge._model["palette"])
    # A scene that loads can still fail to render, for example without a
    # usable graphics adapter.
    window.sceneGraphError.connect(lambda _error, message: _scene_stopped(window, message))
    _watch_for_renderer(window, bridge)
    # Left to interpreter shutdown, the scene is torn down in no fixed order
    # and the process can crash on exit; drop it as the event loop ends.
    app = QCoreApplication.instance()
    if app is not None:
        app.aboutToQuit.connect(bridge.drop_scene)


def _scene_stopped(window, reason: str) -> None:
    """Replace a scene that stopped rendering with the error screen."""

    if not window.isSceneGraphInitialized():
        # A graphics start that failed: a QQuickWindow reports it here on some platforms
        # (Linux), silently on others. Either way the renderer watch relaunches in software
        # rendering once the window has been on screen long enough.
        _LOG.error("Qt Quick view could not start its renderer: %s", reason)
        return
    bridge = window.__dict__.pop("quick_bridge", None)
    if bridge is None:
        return
    _LOG.error("Qt Quick view stopped rendering: %s", reason)
    # Read before the scene is replaced; the export names the backend that failed.
    show_quick_error(window, "scene_graph_error", reason, graphics_api(window))
    bridge.release()


def _renderer_ready(window: QQuickWindow) -> bool:
    """True once Qt Quick has an initialised scene graph that can actually present frames.

    With an RHI backend, Qt can initialise the scene graph and still fail to create the
    window's swap chain (broken GPU driver, RDP, or offscreen D3D11), leaving the window
    blank with an invalid render-target size while ``isSceneGraphInitialized()`` is True.
    Software rendering has no swap chain and is ready as soon as the scene graph is.
    """
    if not window.isSceneGraphInitialized():
        return False
    swap_chain = window.swapChain()
    if swap_chain is None:
        return True
    target = swap_chain.currentFrameRenderTarget()
    return target is not None and target.pixelSize().isValid()


class _RendererWatch(QObject):
    """Watches a QQuickWindow for first-frame readiness or silent renderer failure."""

    def __init__(self, parent: QObject, window) -> None:
        super().__init__(parent)
        self._window = window
        self._shown = 0
        self._done = False
        self._timer = QTimer(self)
        self._timer.setInterval(RENDERER_CHECK_MS)
        self._timer.timeout.connect(self._on_tick)
        window.frameSwapped.connect(self._on_frame_swapped, Qt.ConnectionType.QueuedConnection)
        self._timer.start()

    def _mark_ready(self) -> None:
        if self._done:
            return
        self._done = True
        self._timer.stop()
        try:
            self._window.frameSwapped.disconnect(self._on_frame_swapped)
        except (RuntimeError, TypeError):
            pass
        on_ready = getattr(self._window, "_on_renderer_ready", None)
        if callable(on_ready):
            on_ready()

    @Slot()
    def _on_frame_swapped(self) -> None:
        if not self._done and _renderer_ready(self._window):
            self._mark_ready()

    @Slot()
    def _on_tick(self) -> None:
        if self._done:
            return
        if _renderer_ready(self._window):
            self._mark_ready()
        elif not self._window.isVisible() or self._window.isMinimized():
            self._shown = 0
        else:
            self._shown += 1
            if self._shown >= RENDERER_CHECKS:
                self._done = True
                self._timer.stop()
                _renderer_missing(self._window)


def _watch_for_renderer(window, bridge: QuickBridge) -> None:
    """Catch a graphics start that failed silently.

    Qt logs "Failed to get a QRhi" or "Failed to build or resize swapchain", leaves the
    view Ready, emits no error and tries no other backend. The window may start hidden or
    minimized, so only a window on screen counts.
    """

    if os.environ.get("AUDIOFORGE_SMOKE_TEST"):
        return
    _RendererWatch(bridge, window)


def _renderer_missing(window) -> None:
    """Quit and relaunch once in software rendering, or show the error screen."""

    bridge = window.__dict__.pop("quick_bridge", None)
    if bridge is None:
        return
    # Read before the scene is replaced; the export names the backend that failed.
    api = graphics_api(window)
    _LOG.error("Qt Quick view has no renderer (%s)", api)
    relaunched = os.environ.get(RENDERER_RELAUNCH_ENV)
    # Live audio stays; a login-started copy has it running while the window is hidden.
    spawn_failed = False
    if api != "software" and not relaunched and not window.processor.is_running():
        # Order: close first (closeEvent saves, unregisters the hotkey, stops audio, and can be
        # cancelled), then spawn (it frees the single-instance guard and the D-Bus name so the
        # child can take them, and re-takes them on failure), and quit only if the spawn worked.
        # All of it runs in one event-loop turn, so a failed spawn can show the window again
        # before Qt acts on the last window having closed; the app then stays up with the error
        # screen.
        window._quitting = True
        if window.close():
            if relaunch_with_software_rendering(
                getattr(window, "single_instance", None), getattr(window, "application_bus", None)
            ):
                QCoreApplication.quit()
                bridge.release()
                return
            spawn_failed = True
            window._quitting = False
            if window._tray_icon is not None:
                window._tray_icon.show()
            if window.config.mute_hotkey:
                window._register_mute_hotkey(window.config.mute_hotkey)
            window.show()
    reason = "The graphics renderer did not start"
    if relaunched:
        reason += ", even with software rendering"
    elif spawn_failed:
        reason += ", and AudioForge could not restart itself with software rendering"
    show_quick_error(window, "no_renderer", reason, api)
    bridge.release()
