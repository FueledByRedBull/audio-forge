"""The look of the few stock Qt widgets left: the tray menu, the error screen shown when Qt Quick
cannot draw, and the plain message boxes and pickers that screen falls back to.

Everything else is a Qt Quick scene themed through ``quick_scene.quick_theme``.
"""

from __future__ import annotations

import os

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication, QMenu, QWidget

from .theme import (
    MENU_HOVER_WHITE,
    PALETTE,
    RADIUS_CONTROL,
    RADIUS_ITEM,
    RADIUS_MENU,
    apply_application_look,
    flatten,
)


def create_application(argv: list[str]) -> QApplication:
    """The application object: a QApplication, because the tray icon and its menu are widgets."""
    # Keep Qt Quick's scene graph on the GUI thread (still hardware-accelerated via QRhi).
    # Under the threaded render loop, QQuickPaintedItem.paint() runs on the render thread while
    # the GUI thread blocks in sync, which can deadlock on the Python GIL and read UI state
    # across threads.
    os.environ.setdefault("QSG_RENDER_LOOP", "basic")
    return QApplication(argv)


def themed_menu(parent: QWidget | None = None) -> QMenu:
    """A menu whose rounded corners show what is behind it, not a square frame."""

    menu = QMenu(parent)
    menu.setWindowFlags(
        menu.windowFlags() | Qt.WindowType.FramelessWindowHint | Qt.WindowType.NoDropShadowWindowHint
    )
    menu.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    return menu


def application_stylesheet() -> str:
    """Return the one stylesheet that gives stock Qt widgets the app's look."""

    p = PALETTE
    control = f"border-radius: {RADIUS_CONTROL}px;"
    # Qt menus cannot blur, so the glass is laid over the window ground to stay opaque.
    menu_ground = flatten(p.glass_solid, p.app_surface)
    if QColor(p.glass_solid).alpha() < 255:
        menu_hover, menu_hover_text = flatten(MENU_HOVER_WHITE, menu_ground), p.text_primary
    else:  # a contrast theme: the highlight pair, as every other selected row
        menu_hover, menu_hover_text = p.control_hover, p.hover_text
    return f"""
QToolTip {{ background-color: {p.control_surface}; color: {p.text_primary};
    border: 1px solid {p.border_strong}; padding: 6px 8px; }}

QPushButton {{ background-color: {p.action_secondary}; color: {p.text_primary};
    border: 1px solid {p.control_edge}; {control}
    padding: 6px 10px; }}
QPushButton:hover {{ background-color: {p.control_hover}; color: {p.hover_text}; }}
QPushButton:pressed {{ background-color: {p.control_surface_alt}; }}
QPushButton:focus {{ border-color: {p.focus_ring}; }}
QPushButton:disabled {{ background-color: {p.action_disabled_surface};
    color: {p.action_disabled_text}; border-color: {p.action_disabled_border}; }}

QComboBox, QLineEdit {{ background-color: {p.control_surface};
    color: {p.text_primary}; border: 1px solid {p.control_edge}; {control}
    padding: 5px 8px; selection-background-color: {p.accent};
    selection-color: {p.text_on_accent}; }}
QComboBox:hover, QLineEdit:hover {{
    border-color: {p.text_muted}; }}
QComboBox:focus, QLineEdit:focus {{
    border-color: {p.focus_ring}; }}
QComboBox:disabled, QLineEdit:disabled {{
    background-color: {p.action_disabled_surface};
    color: {p.action_disabled_text}; }}
QComboBox QAbstractItemView {{ background-color: {p.control_surface};
    color: {p.text_primary}; border: 1px solid {p.border_strong};
    selection-background-color: {p.control_hover};
    selection-color: {p.hover_text}; outline: 0; }}

QScrollBar:vertical {{ width: 10px; margin: 0; background: transparent; }}
QScrollBar:horizontal {{ height: 10px; margin: 0; background: transparent; }}
QScrollBar::handle {{ background-color: {p.control_edge};
    border-radius: 4px; margin: 1px; }}
QScrollBar::handle:vertical {{ min-height: 32px; }}
QScrollBar::handle:horizontal {{ min-width: 32px; }}
QScrollBar::handle:hover {{ background-color: {p.text_muted}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

QDialog {{ background-color: {p.pane_surface}; color: {p.text_primary}; }}
QDialog QLabel {{ font-size: 13px; color: {p.text_primary}; }}
QDialog QPushButton {{ min-height: 22px; min-width: 56px; padding: 6px 16px;
    border-radius: {RADIUS_ITEM}px; }}
QDialog QPushButton:default {{ border-color: {flatten(p.accent_edge, p.pane_surface)}; }}
QDialog QPushButton:default:focus {{ border-color: {p.focus_ring}; }}

QMenu {{ background-color: {menu_ground}; color: {p.text_primary};
    border: 1px solid {flatten(p.glass_edge, menu_ground)};
    border-radius: {RADIUS_MENU}px; padding: 6px; }}
QMenu::item {{ min-height: 20px; padding: 8px 18px 8px 34px;
    border-radius: {RADIUS_ITEM}px; }}
QMenu::item:selected {{ background-color: {menu_hover}; color: {menu_hover_text}; }}
QMenu::item:disabled {{ color: {p.action_disabled_text}; }}
QMenu::indicator {{ width: 16px; height: 16px; left: 9px; }}
QMenu::separator {{ height: 1px; background-color: {flatten(p.glass_edge, menu_ground)};
    margin: 6px 8px; }}

QSplitter::handle {{ background: transparent; }}
"""


def apply_application_theme(app: QApplication) -> None:
    """Give the live app, the tests and the screenshot tool the same look."""

    apply_application_look(app)
    app.setStyle("Fusion")
    app.setStyleSheet(application_stylesheet())
