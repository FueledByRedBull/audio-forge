"""Deterministic scene audit shared by the accessibility tests."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtGui import QAccessible
from PySide6.QtQuick import QQuickWindow


Role = QAccessible.Role
Text = QAccessible.Text

# The roles a person operates or reads a value from: each needs a name.
NAMED_ROLES = (
    Role.Button,
    Role.CheckBox,
    Role.ComboBox,
    Role.EditableText,
    Role.PageTab,
    Role.ProgressBar,
    Role.RadioButton,
    Role.ScrollBar,
    Role.Slider,
    Role.SpinBox,
)


@dataclass(frozen=True)
class AccessibilityIssue:
    kind: str
    widget_type: str
    object_name: str


def audit_scene_tree(root: QQuickWindow) -> tuple[AccessibilityIssue, ...]:
    """Return missing-name issues for the user-operable items of a scene window.

    Reads the names the way assistive technology does, through Qt's accessibility layer. A
    window that is not shown counts as hidden to that layer, so every item is judged, shown or not.
    """

    issues: list[AccessibilityIssue] = []
    was_active = QAccessible.isActive()
    QAccessible.setActive(True)
    try:
        pending = [QAccessible.queryAccessibleInterface(root)]
        while pending:
            interface = pending.pop()
            if interface is None:
                continue
            obj = interface.object()
            if (
                interface.role() in NAMED_ROLES
                and not interface.text(Text.Name).strip()
                and not (obj is not None and obj.objectName().startswith("qt_"))
            ):
                issues.append(
                    AccessibilityIssue(
                        kind="missing-accessible-name",
                        widget_type=type(obj).__name__,
                        object_name="" if obj is None else obj.objectName(),
                    )
                )
            pending.extend(interface.child(i) for i in range(interface.childCount()))
    finally:
        QAccessible.setActive(was_active)
    return tuple(issues)
