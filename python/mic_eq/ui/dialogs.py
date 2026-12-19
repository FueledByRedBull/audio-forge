"""Message boxes, text prompts and file pickers, as Qt Quick windows behind one seam.

Every call blocks the way ``QDialog.exec()`` does: it shows a window modal to the
application, transient for ``parent`` (a ``QWindow``), and runs a local event loop until the
window closes. Tests patch the functions and classes here, never Qt's.

A window whose Qt Quick view failed (``quick_view_failure``) cannot draw these windows, so
its dialogs are QtWidgets boxes over the error screen that stands in for it; so are those
asked for with ``plain=True``, before Qt Quick is known to work, and a dialog whose QML did
not load (the log says why). That screen keeps the window's shortcuts, so every kind is
reachable there: Export diagnostics picks a file to save, Ctrl+O one to open, and
Ctrl+Shift+S asks for a preset's name.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from PySide6.QtCore import (
    Property,
    QCoreApplication,
    QMetaObject,
    QObject,
    QTimer,
    QUrl,
    Qt,
    Signal,
    Slot,
)
from PySide6.QtGui import QTextDocumentFragment, QWindow
from PySide6.QtQml import QQmlComponent, QQmlEngine
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QInputDialog,
    QLineEdit,
    QMessageBox,
    QWidget,
)

from .components import Glyph
from .quick_scene import (
    QML_DIR,
    _open_dialogs as _open_dialogs,
    add_import_paths,
    apply_window_icon,
    centre_over,
    close_all_dialogs,
    quick_theme,
    register_dialog,
    run_modal_loop,
    track_theme,
    unregister_dialog,
)

logger = logging.getLogger(__name__)

Icon = Literal["information", "warning", "critical", "question", "about"]
Parent = QWindow | None

_GLYPHS: dict[str, str] = {
    "information": Glyph.INFO,
    "warning": Glyph.WARNING,
    "critical": Glyph.ERROR,
    "question": Glyph.HELP,
    "about": Glyph.INFO,
}
_PLAIN_ICONS = {
    "information": QMessageBox.Icon.Information,
    "warning": QMessageBox.Icon.Warning,
    "critical": QMessageBox.Icon.Critical,
    "question": QMessageBox.Icon.Question,
    "about": QMessageBox.Icon.Information,
}


class DialogLoadError(RuntimeError):
    """A dialog window's QML did not load."""


class _Reply(QObject):
    """What a dialog window sends back: the button, the text or file, and the check."""

    finished = Signal()
    checkedChanged = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.done = False
        self.index: int | None = None
        self.value: str | None = None
        self._checked = False

    def _get_checked(self) -> bool:
        return self._checked

    checked = Property(bool, _get_checked, notify=checkedChanged)

    @Slot(bool)
    def setChecked(self, on: bool) -> None:
        if on != self._checked:
            self._checked = on
            self.checkedChanged.emit()

    @Slot(int)
    def answer(self, index: int) -> None:
        self._finish(index, None)

    @Slot(str)
    def submit(self, value: str) -> None:
        self._finish(None, value)

    @Slot()
    def dismiss(self) -> None:
        """Closed without an answer: Esc, the window's close or the code's."""
        self._finish(None, None)

    def _finish(self, index: int | None, value: str | None) -> None:
        if self.done:
            return
        self.done, self.index, self.value = True, index, value
        self.finished.emit()


_engine: QQmlEngine | None = None
_components: dict[str, QQmlComponent] = {}


def _create(source: str, properties: dict) -> QWindow:
    """A new window from ``source``, with the current theme."""
    global _engine
    if _engine is None:
        _engine = QQmlEngine(QCoreApplication.instance())
        add_import_paths(_engine)
        _components.clear()
    _engine.rootContext().setContextProperty("theme", quick_theme())
    track_theme(_engine.rootContext())
    component = _components.get(source)
    if component is None:
        component = QQmlComponent(_engine, QUrl.fromLocalFile(str(QML_DIR / source)))
        _components[source] = component
    window = component.createWithInitialProperties(properties) if component.isReady() else None
    if not isinstance(window, QWindow):
        errors = "; ".join(error.toString() for error in component.errors())
        raise DialogLoadError(f"{source} did not load: {errors or 'no details were reported'}")
    return window


def _quick_failed(parent: Parent) -> bool:
    """Whether ``parent`` is, or is over, a window whose Qt Quick view could not start or render."""
    window = parent
    while window is not None:
        surface = window.__dict__.get("window_surface")
        if surface is not None and surface.is_quick_failed:
            return True
        if window.__dict__.get("quick_view_failure") is not None:
            return True
        window = window.transientParent()
    return False


def _wait(dialog: QDialog | _QuickDialog) -> int:
    """Block until ``dialog`` is answered: the one place a dialog waits for a person."""
    if isinstance(dialog, QDialog):
        return dialog.exec()
    if not dialog.reply.done:
        run_modal_loop(lambda loop: dialog.reply.finished.connect(lambda: QTimer.singleShot(0, loop.quit)))
    return 0


class _QuickDialog:
    """A dialog window loaded from ``SOURCE``; ``exec()`` returns once it is answered."""

    SOURCE = ""

    def __init__(self, parent: Parent, title: str, *, plain: bool = False) -> None:
        self.parent = parent
        self.title = title
        self.plain = plain or _quick_failed(parent)
        self.reply = _Reply()
        # Queued: a window closed inside its own key or click handler leaves the local event
        # loop waiting.
        self.reply.finished.connect(self._close_window, Qt.ConnectionType.QueuedConnection)
        self.reply.finished.connect(self._forget)
        self.window: QWindow | None = None
        self._plain_box: QDialog | None = None  # the widget box while a plain dialog waits

    def _properties(self) -> dict:
        raise NotImplementedError

    def _exec_plain(self) -> None:
        raise NotImplementedError

    def _plain_parent(self) -> QWidget | None:
        """The error screen standing in for the parent's scene, which a plain box sits over."""
        if self.parent is None:
            return None
        surface = self.parent.__dict__.get("window_surface")
        screen = (
            surface.dialog_parent_widget()
            if surface is not None
            else self.parent.__dict__.get("error_screen")
        )
        return screen if isinstance(screen, QWidget) else None

    def _ensure_window(self) -> QWindow:
        self._remember()
        if self.window is None:
            self.window = _create(
                self.SOURCE, {"vm": self.reply, "title": self.title, **self._properties()}
            )
            if self.parent is not None:
                self.window.setTransientParent(self.parent)
            centre_over(self.window, self.parent)
        return self.window

    def show(self) -> None:
        """Show the window without waiting for it; ``exec`` does this first."""
        window = self._ensure_window()
        apply_window_icon(window)
        window.show()
        apply_window_icon(window, native=True)
        window.requestActivate()

    def _remember(self) -> None:
        if not self.reply.done:
            register_dialog(self)

    def _forget(self) -> None:
        unregister_dialog(self)

    def _dismiss_immediately(self) -> None:
        self.close()
        # At once, not queued: the caller (a quit) goes on before the event loop runs again.
        self._close_window()

    def close(self) -> None:
        """Close as if by Esc: a dialog closed by the code is not answered."""
        self.reply.dismiss()

    def _close_window(self) -> None:
        if self.window is not None:
            self.window.close()
        if self._plain_box is not None:
            self._plain_box.reject()

    def _wait_plain(self, box: QDialog) -> int:
        """Wait for a plain ``box``, open to ``close_all`` meanwhile."""
        self._plain_box = box
        self._remember()
        try:
            return _wait(box)
        finally:
            self._plain_box = None
            self._forget()

    def _run(self) -> None:
        if not self.plain:
            try:
                self.show()
            except DialogLoadError as error:
                logger.error("%s; showing a plain box instead", error)
                self.plain = True
        if self.plain:
            self._exec_plain()
            return
        try:
            _wait(self)
        finally:
            self._forget()
            window, self.window = self.window, None
            if window is not None:
                window.close()
                window.deleteLater()


class MessageDialog(_QuickDialog):
    """A message with buttons named by their text, and an optional check box.

    ``default`` is the button Enter presses (the first when not given) and ``escape`` the
    one Esc and closing the window answer (the last when not given).
    """

    SOURCE = "MessageWindow.qml"

    def __init__(
        self,
        parent: Parent,
        title: str,
        text: str,
        buttons: Sequence[str] = ("OK",),
        *,
        default: str | None = None,
        escape: str | None = None,
        icon: Icon = "question",
        check: str = "",
        rich: bool = False,
        plain: bool = False,
    ) -> None:
        super().__init__(parent, title, plain=plain)
        if not buttons:
            raise ValueError("a message needs at least one button")
        self.text = text
        self.buttons = list(buttons)
        self.default = default if default is not None else self.buttons[0]
        self.escape = escape if escape is not None else self.buttons[-1]
        if self.default not in self.buttons or self.escape not in self.buttons:
            raise ValueError("the default and escape buttons must be among the buttons")
        self.icon: Icon = icon
        self.check = check
        self.rich = rich

    @property
    def checked(self) -> bool:
        return self.reply._get_checked()

    @checked.setter
    def checked(self, on: bool) -> None:
        self.reply.setChecked(on)

    def click(self, button: str) -> None:
        """Answer with ``button``, as pressing it does."""
        self.reply.answer(self.buttons.index(button))

    def result(self) -> str:
        """The button pressed; the escape button when the box closed without one."""
        index = self.reply.index
        return self.buttons[index] if index is not None else self.escape

    def exec(self) -> str:
        self._run()
        return self.result()

    def _properties(self) -> dict:
        return {
            "message": self.text,
            "spokenMessage": (
                QTextDocumentFragment.fromHtml(self.text).toPlainText() if self.rich else self.text
            ),
            "rich": self.rich,
            "glyph": _GLYPHS[self.icon],
            "buttons": self.buttons,
            "defaultIndex": self.buttons.index(self.default),
            "checkText": self.check,
        }

    def _exec_plain(self) -> None:
        box = QMessageBox(_PLAIN_ICONS[self.icon], self.title, self.text, parent=self._plain_parent())
        box.setTextFormat(Qt.TextFormat.RichText if self.rich else Qt.TextFormat.PlainText)
        added = [box.addButton(label, QMessageBox.ButtonRole.AcceptRole) for label in self.buttons]
        box.setDefaultButton(added[self.buttons.index(self.default)])
        box.setEscapeButton(added[self.buttons.index(self.escape)])
        check = QCheckBox(self.check) if self.check else None
        if check is not None:
            box.setCheckBox(check)
        self._wait_plain(box)
        if check is not None:
            self.reply.setChecked(check.isChecked())
        clicked = box.clickedButton()
        index = next((i for i, button in enumerate(added) if button is clicked), None)
        if index is not None:
            self.reply.answer(index)
        else:
            self.reply.dismiss()


class TextPrompt(_QuickDialog):
    """One line of text, with OK and Cancel."""

    SOURCE = "TextPromptWindow.qml"

    def __init__(self, parent: Parent, title: str, label: str, text: str = "") -> None:
        super().__init__(parent, title)
        self.label = label
        self.text = text

    def exec(self) -> str | None:
        """The text entered, or None when cancelled."""
        self._run()
        return self.reply.value

    def _properties(self) -> dict:
        return {"label": self.label, "startText": self.text}

    def _exec_plain(self) -> None:
        box = QInputDialog(self._plain_parent())
        box.setWindowTitle(self.title)
        box.setLabelText(self.label)
        box.setTextEchoMode(QLineEdit.EchoMode.Normal)
        box.setTextValue(self.text)
        if self._wait_plain(box) == int(QDialog.DialogCode.Accepted):
            self.reply.submit(box.textValue())
        else:
            self.reply.dismiss()


class FilePicker(_QuickDialog):
    """Pick one file to open or to save; ``filters`` are name filters such as
    ``"JSON Files (*.json)"``."""

    SOURCE = "FilePickerWindow.qml"

    def __init__(
        self, parent: Parent, title: str, path: str, filters: Sequence[str], *, saving: bool
    ) -> None:
        super().__init__(parent, title)
        self.path = path
        self.filters = list(filters)
        self.saving = saving

    def exec(self) -> str | None:
        """The chosen file's local path, or None when cancelled."""
        self._run()
        value = self.reply.value
        return QUrl(value).toLocalFile() if value else None

    def picker(self) -> QObject:
        """The QML ``FileDialog``, once shown."""
        picker = self.window.findChild(QObject, "filePicker") if self.window is not None else None
        if picker is None:
            raise RuntimeError(f"{self.SOURCE} is not loaded or holds no filePicker")
        return picker

    def _close_window(self) -> None:
        # The system picker leaves this window hidden, and a window that never showed is sent
        # no close (whose handler rejects the picker): end the picker itself.
        picker = self.window.findChild(QObject, "filePicker") if self.window is not None else None
        if picker is not None and picker.property("visible"):
            QMetaObject.invokeMethod(picker, "reject")
        super()._close_window()

    def _properties(self) -> dict:
        # A relative path starts where QFileDialog starts one: the working directory.
        path = Path(self.path) if Path(self.path).is_absolute() else Path.cwd() / self.path
        return {
            "saving": self.saving,
            "folder": QUrl.fromLocalFile(str(path.parent if self.saving else path)),
            "proposedFile": QUrl.fromLocalFile(str(path)) if self.saving else QUrl(),
            "filters": self.filters,
        }

    def show(self) -> None:
        if self.window is not None:
            return
        window = self._ensure_window()
        picker = self.picker()
        picker.setProperty("parentWindow", self.parent if self.parent is not None else window)
        QMetaObject.invokeMethod(picker, "open")
        if not any(
            child.metaObject().className() == "QQuickPlatformFileDialog"
            for child in picker.children()
        ):
            return  # the system picker
        # Qt's own picker is a popup inside its parent window, which must be a Qt Quick
        # window: open it in this one. Closing it here is no answer: its rejected signal would
        # end the dialog before it shows.
        picker.blockSignals(True)
        QMetaObject.invokeMethod(picker, "close")
        picker.blockSignals(False)
        picker.setProperty("parentWindow", window)
        window.show()
        window.requestActivate()
        QMetaObject.invokeMethod(picker, "open")

    def _exec_plain(self) -> None:
        box = QFileDialog(self._plain_parent(), self.title, self.path, ";;".join(self.filters))
        box.setFileMode(
            QFileDialog.FileMode.AnyFile if self.saving else QFileDialog.FileMode.ExistingFile
        )
        box.setAcceptMode(
            QFileDialog.AcceptMode.AcceptSave if self.saving else QFileDialog.AcceptMode.AcceptOpen
        )
        if self._wait_plain(box) == int(QDialog.DialogCode.Accepted) and box.selectedFiles():
            self.reply.submit(QUrl.fromLocalFile(box.selectedFiles()[0]).toString())
        else:
            self.reply.dismiss()


def close_all() -> None:
    """Close every open dialog, Quick, setup scene or plain, the newest first, as Esc does."""
    close_all_dialogs()


def information(parent: Parent, title: str, text: str, *, plain: bool = False) -> None:
    MessageDialog(parent, title, text, icon="information", plain=plain).exec()


def warning(parent: Parent, title: str, text: str, *, plain: bool = False) -> None:
    MessageDialog(parent, title, text, icon="warning", plain=plain).exec()


def critical(parent: Parent, title: str, text: str, *, plain: bool = False) -> None:
    MessageDialog(parent, title, text, icon="critical", plain=plain).exec()


def about(parent: Parent, title: str, html: str) -> None:
    """The application's About text, which is rich text."""
    MessageDialog(parent, title, html, icon="about", rich=True).exec()


def question(
    parent: Parent,
    title: str,
    text: str,
    buttons: Sequence[str] = ("Yes", "No"),
    *,
    default: str | None = None,
    escape: str | None = None,
    icon: Icon = "question",
) -> str:
    """The button pressed; ``escape`` (the last button unless given) when the box was closed."""
    return MessageDialog(
        parent, title, text, buttons, default=default, escape=escape, icon=icon
    ).exec()


def get_text(parent: Parent, title: str, label: str, text: str = "") -> str | None:
    """The text entered, or None when cancelled."""
    return TextPrompt(parent, title, label, text).exec()


def open_file_name(
    parent: Parent, title: str, directory: str, filters: Sequence[str]
) -> str | None:
    """The file chosen to open, or None when cancelled."""
    return FilePicker(parent, title, directory, filters, saving=False).exec()


def save_file_name(parent: Parent, title: str, path: str, filters: Sequence[str]) -> str | None:
    """The file chosen to save to, starting at ``path``, or None when cancelled."""
    return FilePicker(parent, title, path, filters, saving=True).exec()
