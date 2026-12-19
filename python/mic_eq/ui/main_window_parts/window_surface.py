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


class WindowSurface:
    """Owns the active window surface: the main QQuickView or an attached error screen."""

    def __init__(self, window: "MainWindow") -> None:
        self._window = window
        self.error_screen: Any = None
        self.quick_view_failure: str | None = None
        self.quick_view_graphics_api: str = "not_applicable"

    @property
    def has_error_screen(self) -> bool:
        return self.error_screen is not None

    @property
    def is_quick_failed(self) -> bool:
        return self.quick_view_failure is not None

    def handle(self) -> QWindow:
        """The window on screen: the main QQuickView, or the error screen's handle."""
        return self._window if self.error_screen is None else self.error_screen.windowHandle()

    def dialog_parent_widget(self) -> Any:
        """The attached error screen widget, or None while the main QQuickView is active."""
        return self.error_screen

    def attach_error_screen(
        self,
        screen: Any,
        *,
        failure: str,
        graphics_api: str = "not_applicable",
    ) -> None:
        """Record the Quick failure and put ``screen`` in place of the main QQuickView."""
        self.quick_view_failure = failure
        self.quick_view_graphics_api = graphics_api
        shown, state = self.isVisible(), self.windowState()
        screen.setWindowIcon(self._window.icon())
        screen.setMinimumSize(self._window.minimumSize())
        screen.setGeometry(self._window.geometry())
        screen.winId()  # its window handle, which the main window's calls act on
        QQuickView.hide(self._window)
        self.error_screen = screen
        # Mirror into the window's __dict__ for callers that inspect it directly.
        self._window.__dict__["error_screen"] = screen
        self._window.__dict__["quick_view_failure"] = failure
        self._window.__dict__["quick_view_graphics_api"] = graphics_api
        # Top-level, so nothing else ties it to the main window's lifetime.
        self._window.destroyed.connect(screen.deleteLater)
        if shown:
            screen.setWindowState(state)
            screen.show()

    def _call(self, name: str, *args: Any) -> Any:
        """Call the QWindow method ``name`` on whichever window is on screen."""
        surface = self.handle()
        if surface is self._window:
            return getattr(QQuickView, name)(self._window, *args)
        return getattr(surface, name)(*args)

    def show(self) -> None:
        state = self.windowState()
        if state & Qt.WindowState.WindowMinimized:
            self.showMinimized()
        elif state & Qt.WindowState.WindowMaximized:
            self.showMaximized()
        elif state & Qt.WindowState.WindowFullScreen:
            self.showFullScreen()
        else:
            self._call("show")

    def showNormal(self) -> None:
        self._call("showNormal")

    def showMaximized(self) -> None:
        self._call("showMaximized")

    def showMinimized(self) -> None:
        self._call("showMinimized")

    def showFullScreen(self) -> None:
        self._call("showFullScreen")

    def hide(self) -> None:
        self._call("hide")

    def close(self) -> bool:
        return self._call("close")

    def isVisible(self) -> bool:
        return self._call("isVisible")

    def windowState(self) -> Qt.WindowState:
        return self._call("windowState")

    def setWindowState(self, state: Qt.WindowState) -> None:
        self._call("setWindowState", state)

    def windowStates(self) -> Qt.WindowState:
        return self._call("windowStates")

    def setWindowStates(self, states: Qt.WindowState) -> None:
        self._call("setWindowStates", states)

    def raise_(self) -> None:
        self._call("raise_")

    def requestActivate(self) -> None:
        self._call("requestActivate")

    def isMinimized(self) -> bool:
        return bool(self.windowState() & Qt.WindowState.WindowMinimized)


class WindowSurfaceMixin:
    """QWindow calls forwarded to ``self.window_surface``, and what follows a show."""

    def _surface_controller(self: "MainWindow") -> WindowSurface:
        controller = self.__dict__.get("window_surface")
        if controller is None:
            controller = WindowSurface(self)
            self.__dict__["window_surface"] = controller
        return controller

    @property
    def error_screen(self: "MainWindow") -> Any:
        return self._surface_controller().error_screen

    @error_screen.setter
    def error_screen(self: "MainWindow", screen: Any) -> None:
        self._surface_controller().error_screen = screen
        if screen is None:
            self.__dict__.pop("error_screen", None)
        else:
            self.__dict__["error_screen"] = screen

    @property
    def quick_view_failure(self: "MainWindow") -> str | None:
        return self._surface_controller().quick_view_failure

    @quick_view_failure.setter
    def quick_view_failure(self: "MainWindow", failure: str | None) -> None:
        self._surface_controller().quick_view_failure = failure
        self.__dict__["quick_view_failure"] = failure

    @property
    def quick_view_graphics_api(self: "MainWindow") -> str:
        return self._surface_controller().quick_view_graphics_api

    @quick_view_graphics_api.setter
    def quick_view_graphics_api(self: "MainWindow", graphics_api: str) -> None:
        self._surface_controller().quick_view_graphics_api = graphics_api
        self.__dict__["quick_view_graphics_api"] = graphics_api

    # While the error screen stands in for the scene, the window calls act on it.
    def surface(self: "MainWindow") -> QWindow:
        """The window on screen: this one, or the error screen's."""
        return self._surface_controller().handle()

    def _on_surface(self: "MainWindow", name: str, *args: Any) -> Any:
        """Call the QWindow method ``name`` on the surface: this window's own, or the screen's."""
        return self._surface_controller()._call(name, *args)

    def show(self: "MainWindow") -> None:
        self._surface_controller().show()

    def showNormal(self: "MainWindow") -> None:
        self._surface_controller().showNormal()

    def showMaximized(self: "MainWindow") -> None:
        self._surface_controller().showMaximized()

    def showMinimized(self: "MainWindow") -> None:
        self._surface_controller().showMinimized()

    def showFullScreen(self: "MainWindow") -> None:
        self._surface_controller().showFullScreen()

    def hide(self: "MainWindow") -> None:
        self._surface_controller().hide()

    def close(self: "MainWindow") -> bool:
        return self._surface_controller().close()

    def isVisible(self: "MainWindow") -> bool:
        return self._surface_controller().isVisible()

    def windowState(self: "MainWindow") -> Qt.WindowState:
        return self._surface_controller().windowState()

    def setWindowState(self: "MainWindow", state: Qt.WindowState) -> None:
        self._surface_controller().setWindowState(state)

    def windowStates(self: "MainWindow") -> Qt.WindowState:
        return self._surface_controller().windowStates()

    def setWindowStates(self: "MainWindow", states: Qt.WindowState) -> None:
        self._surface_controller().setWindowStates(states)

    def raise_(self: "MainWindow") -> None:
        self._surface_controller().raise_()

    def requestActivate(self: "MainWindow") -> None:
        self._surface_controller().requestActivate()

    def isMinimized(self: "MainWindow") -> bool:
        return self._surface_controller().isMinimized()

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
