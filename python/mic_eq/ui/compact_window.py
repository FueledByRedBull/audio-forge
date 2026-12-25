"""A small window to keep beside a call: the status, the levels, Mute and the preset.

It renders the main window's own scene model (``QuickBridge.model``), so it adds no engine
and no state; it only knows whether it stays on top. The main window opens and closes it.
"""

from __future__ import annotations

import math

from PySide6.QtCore import Property, QObject, QSize, Qt, Signal, Slot
from PySide6.QtGui import QAction, QGuiApplication
from PySide6.QtQml import QQmlProperty
from PySide6.QtQuick import QQuickView

from .quick_scene import QML_DIR, apply_window_icon, load_scene, quick_theme
from .quick_shell import register_qml_types
from .shell_state import ActionControl

COMPACT_SHORTCUT = "Ctrl+Shift+A"
MINIMUM_WIDTH = 320
MINIMUM_HEIGHT = 200


class CompactWindowLoadError(RuntimeError):
    """The compact scene did not load."""


class CompactWindow(QQuickView):
    """The compact call window over the main window's scene model.

    A top-level window of its own, so the taskbar and Alt+Tab list it while the main
    window is hidden; the main window owns its lifetime.
    """

    keepOnTopChanged = Signal()
    expandRequested = Signal()
    closed = Signal()
    # Shown, hidden, minimized or restored: the meters run only while it is on screen.
    shownChanged = Signal()
    focusedChanged = Signal()

    def __init__(self, bridge) -> None:
        super().__init__()
        self.setTitle("AudioForge")
        self.setFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        apply_window_icon(self)
        register_qml_types()
        # The shortcut that opened it closes it again, back to where it came from; the
        # scene's Shortcut runs it.
        self.close_action = QAction("Close compact window", self)
        self.close_action.setShortcut(COMPACT_SHORTCUT)
        self.close_action.setAutoRepeat(False)
        self.close_action.triggered.connect(self.close)
        self.close_control = ActionControl(self.close_action, self)
        reason = load_scene(
            self, QML_DIR / "CompactWindow.qml", quick_theme(), {"ui": bridge, "host": self},
            name="Compact window content",
        )
        if reason is not None:
            raise CompactWindowLoadError(f"The compact window did not load: {reason}")
        scene = self.rootObject()
        follow = self.metaObject().indexOfMethod("_follow_scene_minimum()")
        for name in ("minimumWidth", "minimumHeight"):
            QQmlProperty(scene, name).connectNotifySignal(self, follow)
        self._follow_scene_minimum()
        self.resize(self.minimumSize())
        self.visibleChanged.connect(self.shownChanged)
        self.windowStateChanged.connect(self.shownChanged)
        app = QGuiApplication.instance()
        if isinstance(app, QGuiApplication):
            app.focusWindowChanged.connect(self.focusedChanged)

    @Slot()
    def _follow_scene_minimum(self) -> None:
        scene = self.rootObject()
        self.setMinimumSize(QSize(
            max(MINIMUM_WIDTH, math.ceil(scene.property("minimumWidth"))),
            max(MINIMUM_HEIGHT, math.ceil(scene.property("minimumHeight"))),
        ))

    keepOnTop = Property(
        bool,
        lambda self: bool(self.flags() & Qt.WindowType.WindowStaysOnTopHint),
        notify=keepOnTopChanged,
    )

    closeControl = Property(QObject, lambda self: self.close_control, constant=True)
    # The window itself has the keyboard, not a transient child window over it.
    focused = Property(
        bool, lambda self: QGuiApplication.focusWindow() is self, notify=focusedChanged,
    )

    @Slot(bool)
    def setKeepOnTop(self, on: bool) -> None:
        if on == self.keepOnTop:
            return
        # The native window takes the hint as it is, without losing its place.
        self.setFlag(Qt.WindowType.WindowStaysOnTopHint, on)
        self.keepOnTopChanged.emit()

    @Slot()
    def expand(self) -> None:
        self.expandRequested.emit()

    def show(self) -> None:
        apply_window_icon(self)
        super().show()
        apply_window_icon(self, native=True)

    def closeEvent(self, event) -> None:
        super().closeEvent(event)
        self.closed.emit()
