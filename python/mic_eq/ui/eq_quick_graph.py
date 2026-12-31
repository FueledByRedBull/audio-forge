"""Native Qt Quick input and paint adapter for :class:`EQGraphModel`."""

from __future__ import annotations

from PySide6.QtCore import QObject, Property, Qt, Signal, Slot
from PySide6.QtGui import QFocusEvent, QHoverEvent, QKeyEvent, QMouseEvent, QPainter
from PySide6.QtQuick import QQuickPaintedItem

from .eq_graph import EQGraphGeometry, EQGraphModel, EQGraphRenderer, graph_view


class EQGraphPreview(QQuickPaintedItem):
    """The shared model's curves, read-only: no handles, input or focus."""

    graphChanged = Signal()
    showChanged = Signal()
    hasWarningsChanged = Signal()
    # The graph item paints the band handles a user drags.
    HANDLES = False

    def __init__(self, parent=None):
        super().__init__(parent)
        self._graph: EQGraphModel | None = None
        self._show = "total"
        self._dirty = False
        self._has_warnings = False
        self.setAntialiasing(True)
        self.visibleChanged.connect(self._on_visible_changed)

    def _get_graph(self) -> QObject | None:
        return self._graph

    def _set_graph(self, value: QObject | None) -> None:
        if value is self._graph:
            return
        if value is not None and not isinstance(value, EQGraphModel):
            raise TypeError("EQGraphItem.graph must be an EQGraphModel")
        if self._graph is not None:
            for signal, slot in (
                (self._graph.changed, self._update_graph),
                (self._graph.hoverChanged, self._update_graph),
                (self._graph.spectrumChanged, self._repaint_only),
                (self._graph.dynamicChanged, self._repaint_only),
            ):
                try:
                    signal.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
        self._graph = value
        if self._graph is not None:
            self._graph.changed.connect(self._update_graph)
            self._graph.hoverChanged.connect(self._update_graph)
            # The analyser and live dynamic offsets move no handle: repaint only while visible.
            self._graph.spectrumChanged.connect(self._repaint_only)
            self._graph.dynamicChanged.connect(self._repaint_only)
        self._sync_has_warnings()
        self.graphChanged.emit()
        self.update()

    graph = Property(QObject, _get_graph, _set_graph, notify=graphChanged)

    def _sync_has_warnings(self) -> None:
        has_warnings = bool(self._graph and self._graph.interaction_warnings)
        if has_warnings != self._has_warnings:
            self._has_warnings = has_warnings
            self.hasWarningsChanged.emit()

    def _get_has_warnings(self) -> bool:
        return bool(self._graph and self._graph.interaction_warnings)

    hasWarnings = Property(bool, _get_has_warnings, notify=hasWarningsChanged)

    def _get_show(self) -> str:
        return self._show

    def _set_show(self, value: str) -> None:
        graph_view(value)  # An unknown view is a ValueError.
        if value == self._show:
            return
        self._show = value
        self.showChanged.emit()
        self.update()

    # Which layers the graph draws: "total", "tone" or "auto_eq".
    show = Property(str, _get_show, _set_show, notify=showChanged)

    @Slot()
    def _on_visible_changed(self) -> None:
        if self.isVisible() and self._dirty:
            self._dirty = False
            self.update()

    @Slot()  # Register before QML adds properties to the metaobject.
    def _update_graph(self) -> None:
        self._sync_has_warnings()
        if self.isVisible():
            self._dirty = False
            self.update()
        else:
            self._dirty = True

    @Slot()
    def _repaint_only(self) -> None:
        if self.isVisible():
            self._dirty = False
            self.update()
        else:
            self._dirty = True

    def _is_keyboard_focused(self) -> bool:
        return False

    def paint(self, painter: QPainter) -> None:
        if self._graph is not None:
            EQGraphRenderer.paint(
                painter,
                self._graph,
                self.width(),
                self.height(),
                handles=self.HANDLES,
                show=self._show,
                keyboard_focused=self._is_keyboard_focused(),
            )


class EQGraphItem(EQGraphPreview):
    """A QML graph item that paints and edits the shared model directly."""

    HANDLES = True
    # A handle may have moved: the bands, the selection or the item's size changed.
    handlesChanged = Signal()
    grabbedChanged = Signal()
    visualFocusChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._grabbed = False
        self._visual_focus = False
        self.setAcceptedMouseButtons(Qt.MouseButton.LeftButton)
        self.setAcceptHoverEvents(True)
        for signal in (self.graphChanged, self.widthChanged, self.heightChanged):
            signal.connect(self.handlesChanged)
        self.showChanged.connect(self._sync_pointer)

    @Slot()
    def _update_graph(self) -> None:
        super()._update_graph()
        self._sync_pointer()
        self.handlesChanged.emit()

    @Slot()
    def _sync_pointer(self) -> None:
        """The open hand over a handle, the closed one while it is held; the plain arrow elsewhere.

        The Auto-EQ view has no handles to reach for.
        """
        graph = self._graph
        held = graph is not None and graph.pressed_band_index is not None
        over = graph is not None and graph.hovered_band_index is not None
        if held:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        elif over and self._edits_bands():
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.unsetCursor()
        if held != self._grabbed:
            self._grabbed = held
            self.grabbedChanged.emit()

    def _get_grabbed(self) -> bool:
        return self._grabbed

    # Whether the pointer holds a handle, from the press on; what follows a handle must not lag it.
    grabbed = Property(bool, _get_grabbed, notify=grabbedChanged)

    def _get_visual_focus(self) -> bool:
        return self._visual_focus

    def _is_keyboard_focused(self) -> bool:
        return self._visual_focus

    def _set_visual_focus(self, value: bool) -> None:
        if value != self._visual_focus:
            self._visual_focus = value
            self.visualFocusChanged.emit()
            self.update()

    # True only when focused via keyboard (not mouse click, window activation, or popup close).
    visualFocus = Property(bool, _get_visual_focus, notify=visualFocusChanged)

    def _get_plot_margin_bottom(self) -> float:
        return float(EQGraphGeometry.MARGIN_BOTTOM)

    plotMarginBottom = Property(float, _get_plot_margin_bottom, constant=True)

    def focusInEvent(self, event: QFocusEvent) -> None:
        self._set_visual_focus(
            event.reason()
            not in (
                Qt.FocusReason.MouseFocusReason,
                Qt.FocusReason.ActiveWindowFocusReason,
                Qt.FocusReason.PopupFocusReason,
            )
        )
        super().focusInEvent(event)

    def focusOutEvent(self, event: QFocusEvent) -> None:
        self._set_visual_focus(False)
        super().focusOutEvent(event)

    @Slot(int, result=float)
    def handleX(self, band: int) -> float:
        """Where band ``band``'s handle is drawn across the item, for what points at it."""
        if self._graph is None or not 0 <= band < len(self._graph.bands):
            return 0.0
        return self._graph.band_handle_position(band, self.width(), self.height())[0]

    @Slot(int, result=float)
    def handleBottom(self, band: int) -> float:
        """How far down the item band ``band``'s handle ends, its rings included."""
        if self._graph is None or not 0 <= band < len(self._graph.bands):
            return 0.0
        geometry = self._graph.GEOMETRY
        reach = (
            geometry.SELECTION_RING_RADIUS + EQGraphRenderer.SELECTION_RING_WIDTH / 2
            if band == self._graph.selected_band_index
            else geometry.HANDLE_RADIUS + EQGraphRenderer.HANDLE_RING_WIDTH
        )
        _x, y = self._graph.band_handle_position(band, self.width(), self.height())
        return y + reach

    def _edits_bands(self) -> bool:
        # The Auto-EQ view draws no band handles, so the graph takes no edits on them.
        return graph_view(self._show).bands

    def mousePressEvent(self, event: QMouseEvent) -> None:
        graph = self._graph
        if (
            graph is None
            or not self._edits_bands()
            or event.button() != Qt.MouseButton.LeftButton
            or graph.nearest_band_handle(
                event.position().x(),
                event.position().y(),
                self.width(),
                self.height(),
            )
            is None
        ):
            event.ignore()
            return
        self._set_visual_focus(False)
        self.forceActiveFocus(Qt.FocusReason.MouseFocusReason)
        graph.mouse_press(
            event.position().x(),
            event.position().y(),
            self.width(),
            self.height(),
        )
        # Keeps the page's flick from taking the drag over, touch included.
        self.setKeepMouseGrab(True)
        event.accept()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        graph = self._graph
        if (
            graph is None
            or not self._edits_bands()
            or event.button() != Qt.MouseButton.LeftButton
            or not graph.request_band_reset(
                event.position().x(),
                event.position().y(),
                self.width(),
                self.height(),
            )
        ):
            event.ignore()
            return
        event.accept()

    def hoverMoveEvent(self, event: QHoverEvent) -> None:
        if self._graph is not None:
            self._graph.set_hover(
                event.position().x(), event.position().y(), self.width(), self.height()
            )

    def hoverLeaveEvent(self, event: QHoverEvent) -> None:
        if self._graph is not None:
            self._graph.clear_hover()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        graph = self._graph
        if graph is None or not graph.mouse_move(
            event.position().x(),
            event.position().y(),
            self.width(),
            self.height(),
        ):
            event.ignore()
            return
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        graph = self._graph
        if (
            graph is None
            or event.button() != Qt.MouseButton.LeftButton
            or not graph.mouse_release(
                event.position().x(),
                event.position().y(),
                self.width(),
                self.height(),
            )
        ):
            event.ignore()
            return
        event.accept()

    def mouseUngrabEvent(self) -> None:
        # Also runs after an ordinary release, when no drag is left to finish.
        self.setKeepMouseGrab(False)
        if self._graph is not None:
            self._graph.finish_drag()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if self._graph is None or not self._graph.key_press(
            event.key(), event.modifiers()
        ):
            event.ignore()
            return
        event.accept()
