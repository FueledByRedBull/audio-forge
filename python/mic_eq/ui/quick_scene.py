"""What every Qt Quick scene of the app shares: its theme tokens, how it is loaded, and the
window a setup dialog's scene shows in."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from enum import IntEnum
from pathlib import Path
from typing import Any

from PySide6.QtCore import QEventLoop, QObject, QSize, Qt, QUrl
from PySide6.QtGui import QAccessible, QCloseEvent, QGuiApplication, QHideEvent, QKeyEvent, QWindow
from PySide6.QtQml import QQmlContext, QQmlEngine, QQmlProperty
from PySide6.QtQuick import QQuickView
import shiboken6

from .components import icon_font
from .theme import (
    EASE_PANEL_CLOSE,
    EASE_PANEL_OPEN,
    GLASS,
    PALETTE,
    PRESS_SCALE,
    RADIUS_CARD,
    RADIUS_CONTROL,
    RADIUS_PANEL,
    RADIUS_TOOLBAR,
    RADIUS_TOOLBAR_CONTROL,
    RADIUS_WELL,
    SPRING_CONTROL,
    SPRING_PANEL,
    SPRING_PRESS,
    SYSTEM_CONTRAST_COLORS,
    TYPE_FLOOR_PX,
    TYPE_LEADING,
    TYPE_SCALE_PX,
    TYPE_TICK_PX,
    TYPE_TRACKING_EM,
    display_font_family,
    motion_durations,
    prefers_high_contrast,
    prefers_reduced_motion,
    prefers_reduced_transparency,
    qcolor,
)

QML_DIR = Path(__file__).parent / "qml"

# QML import paths taken out of the environment so child processes do not inherit them; each
# scene's engine gets them directly instead (see app_bootstrap).
_import_paths: list[str] = []
# The root contexts that hold a scene's `theme`, so a change of the desktop's preferences
# reaches the scenes that are open.
_theme_contexts: list[QQmlContext] = []
PREFERENCE_TOKENS = ("reducedMotion", "reducedTransparency", "highContrast")


def keep_import_paths(paths: list[str]) -> None:
    """Have every scene loaded from now on search ``paths`` for QML modules."""
    _import_paths[:] = paths


def quick_theme() -> dict:
    """The theme tokens a scene reads as ``Look.t``."""

    font = icon_font()
    reduced = prefers_reduced_motion()
    durations = motion_durations(reduced)
    return {
        **{k: v for k, v in asdict(PALETTE).items() if isinstance(v, str)},
        "bandColors": list(PALETTE.eq_band_colors),
        "iconFont": font.family() if font is not None else "",
        "radiusCard": RADIUS_CARD,
        "radiusControl": RADIUS_CONTROL,
        "radiusPanel": RADIUS_PANEL,
        "radiusWell": RADIUS_WELL,
        "radiusToolbar": RADIUS_TOOLBAR,
        "radiusToolbarControl": RADIUS_TOOLBAR_CONTROL,
        "radiusGlass": GLASS.radius,
        "glassBlur": GLASS.blur,
        "glassSaturation": GLASS.saturation,
        "glassModalBlur": GLASS.modal_blur,
        "glassModalSaturation": GLASS.modal_saturation,
        # Glass is drawn solid, without its blur, when either is on.
        "reducedTransparency": prefers_reduced_transparency(),
        # A contrast palette the app started with stays in force until it restarts, so it
        # holds the flag up even when the desktop has since turned contrast off.
        "highContrast": SYSTEM_CONTRAST_COLORS is not None or prefers_high_contrast(),
        "typeFloor": TYPE_FLOOR_PX,
        "typeTick": TYPE_TICK_PX,
        "typeScale": dict(TYPE_SCALE_PX),
        # Letter spacing in em and line height as a multiple of the size (see Look.tracking
        # and Look.leading); the display face is "" where the app font serves.
        "typeTracking": dict(TYPE_TRACKING_EM),
        "typeLeading": dict(TYPE_LEADING),
        "displayFont": display_font_family(),
        # Under reduced motion each length is the short fade; a moving property takes 0 ms
        # there through Look.movement, and a busy sweep stops.
        "reducedMotion": reduced,
        "motionColor": durations.color,
        "motionStatus": durations.status,
        "motionCrossfade": durations.crossfade,
        "motionSwitch": durations.switch,
        "motionRow": durations.row,
        "motionScroll": durations.scroll,
        "motionPanelOpen": durations.panel_open,
        "motionPanelClose": durations.panel_close,
        "motionBusy": durations.busy,
        # A pressed button's scale; under reduced motion (Look.reducedMotion) it tints instead.
        "pressScale": PRESS_SCALE,
        "motionPressIn": durations.press_in,
        "motionPressOut": durations.press_out,
        # Easing.BezierSpline control points, ending at (1, 1).
        "easePanelOpen": [*EASE_PANEL_OPEN, 1.0, 1.0],
        "easePanelClose": [*EASE_PANEL_CLOSE, 1.0, 1.0],
        # SpringAnimation parameters; a spring is off under reduced motion, so what it moves snaps.
        "springPanel": SPRING_PANEL.qt(),
        "springControl": SPRING_CONTROL.qt(),
        "springPress": SPRING_PRESS.qt(),
    }


def track_theme(context: QQmlContext) -> None:
    """Have ``refresh_theme`` keep the `theme` of ``context`` current."""
    _theme_contexts[:] = [known for known in _theme_contexts if shiboken6.isValid(known)]
    if context not in _theme_contexts:
        _theme_contexts.append(context)


def refresh_theme() -> bool:
    """Give every open scene the desktop's current motion, transparency and contrast
    preferences; return whether any scene changed.

    A scene reads them as `Look.reducedMotion`, `Look.t.reducedTransparency` and
    `Look.t.highContrast`, so setting a new `theme` updates what is bound to them at once.
    A scene that already agrees is left alone, since every `Look.t` binding re-evaluates.
    """

    theme = quick_theme()
    changed = False
    for context in [known for known in _theme_contexts if shiboken6.isValid(known)]:
        shown = context.contextProperty("theme")
        if not isinstance(shown, dict) or any(shown.get(key) != theme[key] for key in PREFERENCE_TOKENS):
            context.setContextProperty("theme", theme)
            changed = True
    return changed


def add_import_paths(engine: QQmlEngine) -> None:
    """Have ``engine`` search the paths kept by ``keep_import_paths`` for QML modules."""
    for path in _import_paths:
        engine.addImportPath(path)


def load_scene(
    view: QQuickView, source: Path, theme: dict, properties: dict, *, name: str = ""
) -> str | None:
    """Load ``source`` into ``view``; return why it did not load, or ``None`` once it is ready.

    ``name`` names the scene for assistive technology: one pane inside the window, which
    the window's title names.
    """

    engine = view.engine()
    add_import_paths(engine)
    view.setResizeMode(QQuickView.ResizeMode.SizeRootObjectToView)
    view.setColor(qcolor(PALETTE.app_surface))
    view.rootContext().setContextProperty("theme", theme)
    track_theme(view.rootContext())
    view.setInitialProperties(properties)
    view.setSource(QUrl.fromLocalFile(str(source)))
    if view.status() != QQuickView.Status.Ready:
        return "; ".join(error.toString() for error in view.errors()) or "no details were reported"
    if name:
        root = view.rootObject()
        context = QQmlEngine.contextForObject(root)
        QQmlProperty(root, "Accessible.role", context).write(QAccessible.Role.Pane.value)
        QQmlProperty(root, "Accessible.name", context).write(name)
    return None


def window_handle(owner: object) -> QWindow | None:
    """The window ``owner`` shows in: itself when it is one, else what its ``windowHandle()``
    says (the main window, a widget)."""

    if owner is None or isinstance(owner, QWindow):
        return owner
    handle = getattr(owner, "windowHandle", None)
    result = handle() if callable(handle) else None
    return result if isinstance(result, QWindow) else None


def apply_window_icon(window: QWindow, *, native: bool = False) -> None:
    """Apply the AudioForge application icon to a Qt Quick dialog or secondary window."""
    icon = QGuiApplication.windowIcon()
    if icon.isNull():
        from .app_bootstrap import _application_icon

        icon = _application_icon()
    if not icon.isNull():
        window.setIcon(icon)
    if native:
        from .app_bootstrap import apply_windows_window_icon

        apply_windows_window_icon(window)


def centre_over(window: QWindow, host: QWindow | None) -> None:
    """Centre ``window`` over ``host`` while it shows, else on the screen; with no screen
    known, leave it where it is."""

    if host is not None and host.isVisible():
        area = host.geometry()
    else:
        screen = window.screen() or QGuiApplication.primaryScreen()
        if screen is None:
            return
        area = screen.availableGeometry()
    frame = window.geometry()
    frame.moveCenter(area.center())
    window.setPosition(frame.topLeft())


class DialogCode(IntEnum):
    """How a setup dialog ended, as ``exec()`` returns it."""

    Rejected = 0
    Accepted = 1


# All open Quick dialogs (setup dialogs, messages, prompts, pickers), oldest first;
# quitting dismisses them newest first.
_open_dialogs: list[Any] = []


def _dialog_alive(dialog: Any) -> bool:
    return not isinstance(dialog, QObject) or shiboken6.isValid(dialog)


def register_dialog(dialog: Any) -> None:
    """Track ``dialog`` as open in the shared registry."""
    if dialog not in _open_dialogs:
        _open_dialogs.append(dialog)


def unregister_dialog(dialog: Any) -> None:
    """Remove ``dialog`` from the shared registry if present."""
    if dialog in _open_dialogs:
        _open_dialogs.remove(dialog)


def open_dialogs() -> list[Any]:
    """The open Quick dialogs that are still valid, oldest first."""
    return [dialog for dialog in _open_dialogs if _dialog_alive(dialog)]


def close_all_dialogs() -> None:
    """Dismiss every open Quick dialog, newest first."""
    for dialog in reversed(open_dialogs()):
        closer = getattr(dialog, "_dismiss_immediately", None)
        if callable(closer):
            closer()
        else:
            dialog.reject()


def run_modal_loop(
    on_start: Callable[[QEventLoop], object] | None = None,
    on_done: Callable[[], object] | None = None,
) -> None:
    """Run a local modal event loop until quit; the one wait loop for Quick dialogs."""
    loop = QEventLoop()
    if on_start is not None:
        on_start(loop)
    try:
        loop.exec()
    finally:
        if on_done is not None:
            on_done()


class SceneDialog(QQuickView):
    """A setup dialog: a window of its own for one scene, modal to the application, over its
    owner (the main window or another dialog).

    It ends as a ``QDialog`` does: ``done()`` hides it, says how it ended and ends a running
    ``exec()``; closing the window or an Esc no control took rejects it. The caller loads the
    scene (``load_scene``) and releases the window (``deleteLater``) when it is done with it.
    """

    def __init__(self, owner: Any = None, title: str = "") -> None:
        super().__init__()
        # What the dialog opened over: the main window, another dialog, or what a test stands in.
        self.owner: Any = owner
        self.setTitle(title)
        self.setFlags(Qt.WindowType.Dialog)
        self.setModality(Qt.WindowModality.ApplicationModal)
        self._dialog_host = window_handle(owner)
        if self._dialog_host is not None:
            self.setTransientParent(self._dialog_host)
        self._dialog_result = DialogCode.Rejected
        self._dialog_loop: QEventLoop | None = None
        self._dialog_placed = False
        apply_window_icon(self)

    def fit_to_screen(
        self,
        *,
        preferred_width: int,
        preferred_height: int,
        minimum_width: int = 420,
        minimum_height: int = 320,
    ) -> None:
        """Clamp the first and the smallest size to the screen the dialog opens on."""

        host = self._dialog_host
        screen = (host.screen() if host is not None else None) or QGuiApplication.primaryScreen()
        if screen is None:
            self.setMinimumSize(QSize(minimum_width, minimum_height))
            self.resize(preferred_width, preferred_height)
            return
        available = screen.availableGeometry()
        width = min(preferred_width, max(320, available.width() - 48))
        height = min(preferred_height, max(240, available.height() - 48))
        self.setMinimumSize(QSize(min(minimum_width, width), min(minimum_height, height)))
        self.resize(width, height)

    def show(self) -> None:
        if not self._dialog_placed:
            # Centred over the owner the first time, as a dialog opens.
            self._dialog_placed = True
            centre_over(self, self._dialog_host)
        apply_window_icon(self)
        register_dialog(self)
        super().show()
        apply_window_icon(self, native=True)
        self.requestActivate()

    def exec(self) -> int:
        """Show modal to the application and wait until the dialog is done; return how it ended."""
        self.setModality(Qt.WindowModality.ApplicationModal)
        self._dialog_result = DialogCode.Rejected
        self.show()
        if self.isVisible():
            def _bind(loop: QEventLoop) -> None:
                self._dialog_loop = loop

            run_modal_loop(_bind, lambda: setattr(self, "_dialog_loop", None))
        return int(self._dialog_result)

    def result(self) -> int:
        return int(self._dialog_result)

    def done(self, code: int) -> None:
        self._dialog_result = DialogCode(code)
        self.hide()
        self._stop_waiting()

    def accept(self) -> None:
        self.done(DialogCode.Accepted)

    def reject(self) -> None:
        self.done(DialogCode.Rejected)

    def _dismiss_immediately(self) -> None:
        self.reject()

    def _stop_waiting(self) -> None:
        unregister_dialog(self)
        if self._dialog_loop is not None:
            self._dialog_loop.quit()

    def hideEvent(self, event: QHideEvent) -> None:
        # Hidden is done, as a QDialog: a running exec() returns the result it has.
        self._stop_waiting()
        super().hideEvent(event)

    def closeEvent(self, event: QCloseEvent) -> None:
        # The window's close button and Alt+F4 answer as Cancel; a dialog that stays open
        # (its reject asked first, or refused) keeps its window.
        if self.isVisible():
            self.reject()
            if self.isVisible():
                event.ignore()
                return
        event.accept()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        super().keyPressEvent(event)
        if not event.isAccepted() and event.key() == Qt.Key.Key_Escape:
            event.accept()
            self.reject()
