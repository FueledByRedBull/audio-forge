"""What every Qt Quick scene of the app shares: its theme tokens and how it is loaded."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtQml import QQmlEngine
from PySide6.QtQuickWidgets import QQuickWidget

from .components import icon_font
from .theme import (
    EASE_PANEL_CLOSE,
    EASE_PANEL_OPEN,
    GLASS,
    PALETTE,
    RADIUS_CARD,
    RADIUS_CONTROL,
    RADIUS_PANEL,
    RADIUS_TOOLBAR,
    RADIUS_TOOLBAR_CONTROL,
    RADIUS_WELL,
    SYSTEM_CONTRAST_COLORS,
    TYPE_FLOOR_PX,
    TYPE_SCALE_PX,
    TYPE_TICK_PX,
    motion_durations,
    prefers_reduced_motion,
    prefers_reduced_transparency,
    qcolor,
)

QML_DIR = Path(__file__).parent / "qml"

# QML import paths taken out of the environment so child processes do not inherit them; each
# scene's engine gets them directly instead (see app_bootstrap).
_import_paths: list[str] = []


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
        "highContrast": SYSTEM_CONTRAST_COLORS is not None,
        "typeFloor": TYPE_FLOOR_PX,
        "typeTick": TYPE_TICK_PX,
        "typeScale": dict(TYPE_SCALE_PX),
        # Under reduced motion each length is the short fade; a moving property takes 0 ms
        # there through Look.movement, and a busy sweep stops.
        "reducedMotion": reduced,
        "motionColor": durations.color,
        "motionStatus": durations.status,
        "motionCrossfade": durations.crossfade,
        "motionSwitch": durations.switch,
        "motionRow": durations.row,
        "motionPanelOpen": durations.panel_open,
        "motionPanelClose": durations.panel_close,
        "motionBusy": durations.busy,
        # Easing.BezierSpline control points, ending at (1, 1).
        "easePanelOpen": [*EASE_PANEL_OPEN, 1.0, 1.0],
        "easePanelClose": [*EASE_PANEL_CLOSE, 1.0, 1.0],
    }


def add_import_paths(engine: QQmlEngine) -> None:
    """Have ``engine`` search the paths kept by ``keep_import_paths`` for QML modules."""
    for path in _import_paths:
        engine.addImportPath(path)


def load_scene(view: QQuickWidget, source: Path, theme: dict, properties: dict) -> str | None:
    """Load ``source`` into ``view``; return why it did not load, or ``None`` once it is ready."""

    engine = view.engine()
    add_import_paths(engine)
    view.setResizeMode(QQuickWidget.ResizeMode.SizeRootObjectToView)
    view.setClearColor(qcolor(PALETTE.app_surface))
    view.rootContext().setContextProperty("theme", theme)
    view.setInitialProperties(properties)
    view.setSource(QUrl.fromLocalFile(str(source)))
    if view.status() == QQuickWidget.Status.Ready:
        return None
    return "; ".join(error.toString() for error in view.errors()) or "no details were reported"
