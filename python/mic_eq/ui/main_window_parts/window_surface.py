"""The window on screen: this one, or the error screen standing in for the scene."""
# The methods annotate ``self`` as the window that inherits them, which is not a supertype of the mixin.
# pyright: reportGeneralTypeIssues=false

from typing import TYPE_CHECKING, Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QWindow
from PySide6.QtQuick import QQuickView

from ..quick_scene import refresh_theme
from ..theme import contrast_theme_changed

if TYPE_CHECKING:
    from ..main_window import MainWindow


class WindowSurfaceMixin:
    """QWindow calls forwarded to whichever window is showing, and what follows a show."""

    # While the error screen stands in for the scene, the window calls act on it.
    def surface(self: "MainWindow") -> QWindow:
        """The window on screen: this one, or the error screen's."""
        screen = self.__dict__.get("error_screen")
        return self if screen is None else screen.windowHandle()

    def _on_surface(self: "MainWindow", name: str, *args: Any) -> Any:
        """Call the QWindow method ``name`` on the surface: this window's own, or the screen's."""
        surface = self.surface()
        return getattr(QQuickView, name)(self, *args) if surface is self else getattr(surface, name)(*args)

    def show(self: "MainWindow") -> None:
        state = self.windowState()
        if state & Qt.WindowState.WindowMinimized:
            self.showMinimized()
        elif state & Qt.WindowState.WindowMaximized:
            self.showMaximized()
        elif state & Qt.WindowState.WindowFullScreen:
            self.showFullScreen()
        else:
            self._on_surface("show")

    def showNormal(self: "MainWindow") -> None:
        self._on_surface("showNormal")

    def showMaximized(self: "MainWindow") -> None:
        self._on_surface("showMaximized")

    def showMinimized(self: "MainWindow") -> None:
        self._on_surface("showMinimized")

    def showFullScreen(self: "MainWindow") -> None:
        self._on_surface("showFullScreen")

    def hide(self: "MainWindow") -> None:
        self._on_surface("hide")

    def close(self: "MainWindow") -> bool:
        return self._on_surface("close")

    def isVisible(self: "MainWindow") -> bool:
        return self._on_surface("isVisible")

    def windowState(self: "MainWindow") -> Qt.WindowState:
        return self._on_surface("windowState")

    def setWindowState(self: "MainWindow", state: Qt.WindowState) -> None:
        self._on_surface("setWindowState", state)

    def windowStates(self: "MainWindow") -> Qt.WindowState:
        return self._on_surface("windowStates")

    def setWindowStates(self: "MainWindow", states: Qt.WindowState) -> None:
        self._on_surface("setWindowStates", states)

    def raise_(self: "MainWindow") -> None:
        self._on_surface("raise_")

    def requestActivate(self: "MainWindow") -> None:
        self._on_surface("requestActivate")

    def isMinimized(self: "MainWindow") -> bool:
        return bool(self.windowState() & Qt.WindowState.WindowMinimized)

    def _note_normal_geometry(self: "MainWindow") -> None:
        if QQuickView.windowState(self) == Qt.WindowState.WindowNoState:
            self._normal_geometry = self.geometry()

    def on_shown(self: "MainWindow") -> None:
        """The window, or the screen standing in for it, came on screen."""
        self.engine_session.reopen()
        watch = self.__dict__.get("virtual_microphone_watch")
        if watch is not None:
            watch.resume()  # _shutdown stopped it; a window shown again still needs it
        self._sync_meter_timer()
        self._replay_pending_update_notice()

    def on_theme_changed(self: "MainWindow") -> None:
        # The desktop's motion, transparency and contrast preferences may be what changed.
        refresh_theme()
        if "status_message" in self.__dict__ and contrast_theme_changed():
            self.status_message.showMessage(
                "Restart AudioForge to match the new Windows contrast colors", 8000
            )
