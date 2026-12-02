"""The tray icon and its menu.

Qt offers a tray icon only in QtWidgets, and its context menu is a QMenu; with the screen shown
when Qt Quick cannot draw, they are the only widgets the app shows.
"""

from __future__ import annotations

from PySide6.QtCore import QObject
from PySide6.QtGui import QAction, QIcon
from PySide6.QtWidgets import QSystemTrayIcon

from .widget_style import themed_menu

__all__ = ["QSystemTrayIcon", "TrayIcon", "tray_available"]


def tray_available() -> bool:
    return QSystemTrayIcon.isSystemTrayAvailable()


class TrayIcon(QSystemTrayIcon):
    """The icon with its menu of ``entries``; ``None`` stands for a separator."""

    def __init__(self, icon: QIcon, parent: QObject, entries: list[QAction | None]) -> None:
        super().__init__(icon, parent)
        # A QMenu takes only a widget as its parent, so the icon keeps it.
        self.menu = themed_menu(None)
        for entry in entries:
            if entry is None:
                self.menu.addSeparator()
            else:
                self.menu.addAction(entry)
        self.setContextMenu(self.menu)
