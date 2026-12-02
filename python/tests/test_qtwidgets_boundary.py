"""QtWidgets stays in the tray and the renderer-failure path (docs/adr/0004)."""

from __future__ import annotations

import ast
from pathlib import Path

import mic_eq

PACKAGE = Path(mic_eq.__file__).parent

# Each module that may import QtWidgets, and why it must.
WIDGET_MODULES = {
    # The system tray: Qt's only tray on Windows is QSystemTrayIcon, with a QMenu.
    "ui/tray.py",
    # The QApplication the tray needs, and the stylesheet of the tray menu and the plain boxes.
    "ui/widget_style.py",
    # The screen shown when Qt Quick cannot render; it cannot be a QML scene.
    "ui/quick_error_screen.py",
    # The plain message boxes, prompts and pickers shown over that screen.
    "ui/dialogs.py",
}


def _imports_qtwidgets(source: Path) -> bool:
    for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module is not None:
            names = [node.module]
        elif isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        else:
            continue
        if any(name == "PySide6.QtWidgets" or name.startswith("PySide6.QtWidgets.") for name in names):
            return True
        if isinstance(node, ast.ImportFrom) and node.module == "PySide6" and any(
            alias.name == "QtWidgets" for alias in node.names
        ):
            return True
    return False


def _widget_importers() -> set[str]:
    return {
        source.relative_to(PACKAGE).as_posix()
        for source in PACKAGE.rglob("*.py")
        if _imports_qtwidgets(source)
    }


def test_only_the_tray_and_the_failure_path_import_qtwidgets():
    assert _widget_importers() - WIDGET_MODULES == set()


def test_every_allowed_widget_module_still_needs_it():
    # An entry whose module no longer imports QtWidgets would widen the allowance unseen.
    assert WIDGET_MODULES - _widget_importers() == set()


def test_the_scan_sees_each_import_form(tmp_path):
    forms = {
        "from_module.py": "from PySide6.QtWidgets import QWidget\n",
        "plain.py": "import PySide6.QtWidgets\n",
        "from_package.py": "from PySide6 import QtGui, QtWidgets\n",
        "nested.py": "def build():\n    from PySide6.QtWidgets import QMenu\n    return QMenu\n",
    }
    for name, text in forms.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
        assert _imports_qtwidgets(tmp_path / name), name
    (tmp_path / "clean.py").write_text("from PySide6.QtGui import QWindow\n", encoding="utf-8")
    assert not _imports_qtwidgets(tmp_path / "clean.py")
