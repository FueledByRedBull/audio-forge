"""A menu as data: the window's commands, in order, for a Qt Quick menu to show.

The actions stay the one owner of each command, as they were in the widget menus: their text,
check state, enabled state and tooltip are what the menu shows, and choosing an entry triggers
the action. The scene asks for the entries each time the menu opens, after ``aboutToShow``, so
a menu that lists live data (the microphones, the custom presets) refreshes there.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QObject, Signal, Slot
from PySide6.QtGui import QAction, QKeySequence

from .components import plain_label


class ActionMenu(QObject):
    """An ordered list of actions, separators and submenus."""

    aboutToShow = Signal()
    # An entry of this menu or of one of its submenus was chosen.
    triggered = Signal(QAction)

    def __init__(self, title: str = "", parent: QObject | None = None) -> None:
        super().__init__(parent)
        # The entry that stands for this menu inside its parent menu, as QMenu.menuAction().
        self._menu_action = QAction(title, self)
        self._entries: list[QAction] = []
        self._submenus: dict[QAction, ActionMenu] = {}

    def title(self) -> str:
        return self._menu_action.text()

    def setTitle(self, title: str) -> None:
        self._menu_action.setText(title)

    def menuAction(self) -> QAction:
        return self._menu_action

    def actions(self) -> list[QAction]:
        return list(self._entries)

    def isEmpty(self) -> bool:
        return not self._entries

    def submenu(self, action: QAction) -> ActionMenu | None:
        """The menu ``action`` opens, when it is a submenu's entry."""
        return self._submenus.get(action)

    def submenus(self) -> list[ActionMenu]:
        return [self._submenus[action] for action in self._entries if action in self._submenus]

    def addAction(self, item: str | QAction) -> QAction:
        action = QAction(item, self) if isinstance(item, str) else item
        self._entries.append(action)
        action.triggered.connect(self._relay)
        return action

    def addMenu(self, item: str | ActionMenu) -> ActionMenu:
        menu = ActionMenu(item, self) if isinstance(item, str) else item
        self._entries.append(menu.menuAction())
        self._submenus[menu.menuAction()] = menu
        menu.triggered.connect(self.triggered)
        return menu

    def addSeparator(self) -> QAction:
        separator = QAction(self)
        separator.setSeparator(True)
        self._entries.append(separator)
        return separator

    def removeAction(self, action: QAction) -> None:
        if action in self._entries:
            self._entries.remove(action)
            if action in self._submenus:
                self._submenus.pop(action).triggered.disconnect(self.triggered)
            elif not action.isSeparator():
                action.triggered.disconnect(self._relay)

    def clear(self) -> None:
        for action in list(self._entries):
            self.removeAction(action)
            if action.parent() is self:
                action.deleteLater()

    def _relay(self) -> None:
        action = self.sender()
        if isinstance(action, QAction):
            self.triggered.emit(action)

    @Slot(result="QVariantList")
    def entries(self) -> list[dict[str, Any]]:
        """What the menu shows now: ``aboutToShow`` runs first. A hidden action is left out."""

        self.aboutToShow.emit()
        rows: list[dict[str, Any]] = []
        for index, action in enumerate(self._entries):
            if not action.isVisible():
                continue
            if action.isSeparator():
                # No separator first, last or twice in a row, as a QMenu collapses them.
                if rows and not rows[-1]["separator"]:
                    rows.append({"separator": True, "index": index})
                continue
            # As the widget menu read it: no mnemonic marker, the ellipsis of a command that asks first.
            text, tip = plain_label(action.text()) + ("..." if action.text().endswith("...") else ""), action.toolTip()
            rows.append({
                "separator": False,
                "index": index,
                "text": text,
                # An action without a tooltip of its own reports its text as one.
                "toolTip": "" if tip in (text, action.iconText()) else tip,
                "enabled": action.isEnabled(),
                "checkable": action.isCheckable(),
                "checked": action.isChecked(),
                "shortcut": action.shortcut().toString(QKeySequence.SequenceFormat.NativeText),
                "submenu": self._submenus.get(action),
            })
        if rows and rows[-1]["separator"]:
            rows.pop()
        return rows

    @Slot(int)
    def activate(self, index: int) -> None:
        """Choose the entry at ``index`` of ``actions()``: an enabled action is triggered."""

        if 0 <= index < len(self._entries):
            action = self._entries[index]
            if action.isEnabled() and action not in self._submenus and not action.isSeparator():
                action.trigger()
