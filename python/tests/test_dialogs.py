"""The dialog service: real QML windows answered with the keyboard and the mouse."""

from __future__ import annotations

import ast
import logging
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from PySide6.QtCore import QMetaObject, QObject, QPointF, Qt, QTimer
from PySide6.QtGui import QAccessible, QGuiApplication, QWindow
from PySide6.QtQuick import QQuickItem
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QDialog, QMessageBox

from mic_eq.ui import dialogs
from mic_eq.ui.quick_scene import SceneDialog

_WAIT = dialogs._wait  # conftest refuses every wait; these tests answer theirs


@pytest.fixture(autouse=True)
def real_waits(monkeypatch):
    monkeypatch.setattr(dialogs, "_wait", _WAIT)


@pytest.fixture
def host(qapp) -> Iterator[QWindow]:
    window = QWindow()
    window.resize(400, 300)
    window.show()
    yield window
    window.close()
    window.deleteLater()


@pytest.fixture
def answer(qapp) -> Iterator[Callable[[Callable[[Any], None]], None]]:
    """``answer(act)``: once the next dialog's window is active, ``act(dialog)`` answers it.

    A failure inside ``act`` closes the dialog, so ``exec`` returns and the test fails.
    """
    failures: list[BaseException] = []

    def schedule(act: Callable[[Any], None]) -> None:
        def run() -> None:
            dialog = dialogs._open_dialogs[-1]
            try:
                assert dialog.window is not None and QTest.qWaitForWindowActive(dialog.window)
                act(dialog)
            except BaseException as error:  # noqa: BLE001 - re-raised after exec returns
                failures.append(error)
                dialog.close()

        QTimer.singleShot(0, run)

    yield schedule
    if failures:
        raise failures[0]


def _items(item: QQuickItem) -> Iterator[QQuickItem]:
    # Repeater delegates have no QObject parent, so findChild misses them.
    for child in item.childItems():
        yield child
        yield from _items(child)


def _item(dialog: Any, name: str) -> QQuickItem:
    return next(i for i in _items(dialog.window.contentItem()) if i.objectName() == name)


def _click(dialog: Any, name: str) -> None:
    item = _item(dialog, name)
    centre = item.mapToScene(QPointF(item.width() / 2, item.height() / 2)).toPoint()
    QTest.mouseClick(dialog.window, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, centre)


def _key(key: Qt.Key) -> Callable[[Any], None]:
    return lambda dialog: QTest.keyClick(dialog.window, key)


# ---- messages ------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["information", "warning", "critical"])
@pytest.mark.parametrize("parented", [True, False], ids=["with a parent", "without one"])
def test_a_notice_shows_its_title_text_and_one_ok_button(host, answer, kind, parented):
    seen: dict[str, Any] = {}

    def look(dialog: Any) -> None:
        seen.update(
            title=dialog.window.title(), text=_item(dialog, "messageText").property("text"),
            buttons=dialog.buttons, icon=dialog.icon, parent=dialog.window.transientParent(),
        )
        QTest.keyClick(dialog.window, Qt.Key.Key_Return)

    answer(look)
    parent = host if parented else None
    assert getattr(dialogs, kind)(parent, "Title", "Body text") is None

    assert seen == {
        "title": "Title", "text": "Body text", "buttons": ["OK"], "icon": kind,
        "parent": parent,
    }
    assert dialogs._open_dialogs == []


def test_enter_presses_the_default_button_where_focus_starts(host, answer):
    focused: list[str] = []

    def press(dialog: Any) -> None:
        focused.append(dialog.window.activeFocusItem().objectName())
        QTest.keyClick(dialog.window, Qt.Key.Key_Return)

    answer(press)
    reply = dialogs.question(host, "Unsaved", "Save?", ("Save", "Discard", "Cancel"), default="Discard")

    assert reply == "Discard" and focused == ["messageButton1"]


def test_without_a_default_enter_presses_the_first_button(host, answer):
    answer(_key(Qt.Key.Key_Return))
    assert dialogs.question(host, "Question", "Go on?") == "Yes"


@pytest.mark.parametrize(
    ("escape", "expected"), [(None, "Cancel"), ("Discard", "Discard")], ids=["last", "named"]
)
def test_escape_answers_the_escape_button(host, answer, escape, expected):
    answer(_key(Qt.Key.Key_Escape))
    reply = dialogs.question(
        host, "Unsaved", "Save?", ("Save", "Discard", "Cancel"), default="Save", escape=escape
    )
    assert reply == expected


def test_closing_the_window_answers_the_escape_button(host, answer):
    answer(lambda dialog: dialog.window.close())
    assert dialogs.question(host, "Question", "Go on?", default="Yes") == "No"


@pytest.mark.parametrize("button", ["Save", "Discard", "Cancel"])
def test_clicking_a_button_answers_with_it(host, answer, button):
    buttons = ["Save", "Discard", "Cancel"]
    answer(lambda dialog: _click(dialog, f"messageButton{buttons.index(button)}"))
    assert dialogs.question(host, "Unsaved", "Save?", buttons) == button


@pytest.mark.parametrize("tick", [False, True])
def test_the_check_box_value_comes_back_with_the_answer(host, answer, tick):
    box = dialogs.MessageDialog(
        host, "Quit", "Quit now?", ("Quit", "Cancel"), default="Cancel", check="Don't ask again"
    )

    def press(dialog: Any) -> None:
        assert _item(dialog, "messageCheck").isVisible()
        if tick:
            _click(dialog, "messageCheck")
        _click(dialog, "messageButton0")

    answer(press)
    assert box.exec() == "Quit"
    assert box.checked is tick


def test_without_a_check_text_there_is_no_check_box(host, answer):
    visible: list[bool] = []

    def press(dialog: Any) -> None:
        visible.append(_item(dialog, "messageCheck").isVisible())
        QTest.keyClick(dialog.window, Qt.Key.Key_Escape)

    answer(press)
    dialogs.question(host, "Question", "Go on?")
    assert visible == [False]


def test_the_window_text_and_buttons_have_names_for_a_screen_reader(host, answer):
    read: list[list[str]] = []
    was_active = QAccessible.isActive()
    QAccessible.setActive(True)

    def names(dialog: Any) -> None:
        def name(item: Any) -> str:
            return QAccessible.queryAccessibleInterface(item).text(QAccessible.Text.Name)

        buttons = [f"messageButton{index}" for index in range(len(dialog.buttons))]
        read.append(
            [name(dialog.window), name(_item(dialog, "messageText"))]
            + [name(_item(dialog, button)) for button in buttons]
        )
        QTest.keyClick(dialog.window, Qt.Key.Key_Escape)

    try:
        answer(names)
        dialogs.about(host, "About AudioForge", "<b>AudioForge</b> processes your voice.")
        answer(names)
        dialogs.question(host, "Stop audio?", "Callers will hear nothing.", ("Stop audio", "Keep running"))
    finally:
        QAccessible.setActive(was_active)

    # Rich text is read as its words, not its markup.
    assert read == [
        ["About AudioForge", "AudioForge processes your voice.", "OK"],
        ["Stop audio?", "Callers will hear nothing.", "Stop audio", "Keep running"],
    ]


def test_the_default_and_escape_must_be_buttons_of_the_box(host):
    with pytest.raises(ValueError):
        dialogs.MessageDialog(host, "Title", "Text", ("Yes", "No"), default="Maybe")
    with pytest.raises(ValueError):
        dialogs.MessageDialog(host, "Title", "Text", ("Yes", "No"), escape="Maybe")
    with pytest.raises(ValueError):
        dialogs.MessageDialog(host, "Title", "Text", ())


def test_close_all_dismisses_every_open_dialog_newest_first(host, qapp):
    first = dialogs.MessageDialog(host, "First", "Text", ("OK", "Cancel"))
    second = dialogs.MessageDialog(host, "Second", "Text", ("OK", "Cancel"))
    first.show()
    second.show()
    assert dialogs._open_dialogs == [first, second]

    dialogs.close_all()
    qapp.processEvents()

    assert dialogs._open_dialogs == []
    assert (first.result(), second.result()) == ("Cancel", "Cancel")
    assert first.window is not None and not first.window.isVisible()
    assert second.window is not None and not second.window.isVisible()


def test_close_all_shares_one_registry_with_scene_dialogs(host, qapp):
    order: list[str] = []
    setup = SceneDialog(host, "Setup")
    setup_reject = setup.reject
    setup.reject = lambda: (order.append("setup"), setup_reject())  # type: ignore[method-assign]
    message = dialogs.MessageDialog(host, "Confirm", "Continue?", ("OK", "Cancel"))
    message_close = message.close
    message.close = lambda: (order.append("message"), message_close())  # type: ignore[method-assign]

    setup.show()
    message.show()
    try:
        assert dialogs._open_dialogs == [setup, message]
        dialogs.close_all()
        qapp.processEvents()
        assert order == ["message", "setup"]
        assert dialogs._open_dialogs == []
        assert not setup.isVisible()
        assert message.result() == "Cancel"
    finally:
        setup.hide()
        setup.deleteLater()


# ---- text prompt ---------------------------------------------------------------------------


def _type(text: str) -> Callable[[Any], None]:
    def act(dialog: Any) -> None:
        for character in text:
            # The stubs miss the QWindow overload that takes a character.
            QTest.keyClick(dialog.window, character)  # pyright: ignore[reportCallIssue, reportArgumentType]

    return act


def test_the_prompt_starts_with_the_text_selected_and_enter_submits_what_was_typed(host, answer):
    seen: list[str] = []

    def type_and_enter(dialog: Any) -> None:
        field = _item(dialog, "promptField")
        seen.append(field.property("selectedText"))
        _type("Warm")(dialog)
        QTest.keyClick(dialog.window, Qt.Key.Key_Return)

    answer(type_and_enter)
    assert dialogs.get_text(host, "Save Preset As", "Preset name:", "Old name") == "Warm"
    assert seen == ["Old name"]


def test_ok_submits_the_text(host, answer):
    answer(lambda dialog: _click(dialog, "promptOk"))
    assert dialogs.get_text(host, "Save Preset As", "Preset name:", "Kept") == "Kept"


@pytest.mark.parametrize(
    "cancel",
    [_key(Qt.Key.Key_Escape), lambda dialog: _click(dialog, "promptCancel"),
     lambda dialog: dialog.window.close()],
    ids=["escape", "cancel", "close"],
)
def test_cancelling_the_prompt_gives_none(host, answer, cancel):
    answer(cancel)
    assert dialogs.get_text(host, "Save Preset As", "Preset name:", "Kept") is None


def test_the_prompt_field_is_named_by_its_label(host, answer):
    names: list[str] = []
    was_active = QAccessible.isActive()
    QAccessible.setActive(True)

    def read(dialog: Any) -> None:
        field = _item(dialog, "promptField")
        names.append(QAccessible.queryAccessibleInterface(field).text(QAccessible.Text.Name))
        QTest.keyClick(dialog.window, Qt.Key.Key_Escape)

    try:
        answer(read)
        dialogs.get_text(host, "Save Preset As", "Preset name:")
    finally:
        QAccessible.setActive(was_active)
    assert names == ["Preset name:"]


# ---- file pickers --------------------------------------------------------------------------


def _wait_until(condition, timeout_ms: int = 5000) -> bool:
    """Run the event loop in short slices until ``condition()`` holds or time runs out."""
    deadline = time.monotonic() + timeout_ms / 1000
    while not condition() and time.monotonic() < deadline:
        QTest.qWait(5)
    return condition()


def _accept_only_file(dialog: Any) -> None:
    """Pick the folder's one file in Qt's own picker, as a click on it does, and accept."""
    listing = next(
        child for child in dialog.window.findChildren(QObject)
        if child.objectName() == "fileDialogListView"
    )
    # The folder is read in the background, and the selection follows the current entry later.
    # Under parallel test load on Windows, ListView can start at currentIndex == 0 before the
    # picker's selection binding settles, making a plain setProperty("currentIndex", 0) a no-op.
    assert _wait_until(lambda: listing.property("count") == 1)

    def _select_first_entry() -> bool:
        if not dialog.picker().property("selectedFile").isEmpty():
            return True
        listing.setProperty("currentIndex", -1)
        listing.setProperty("currentIndex", 0)
        return not dialog.picker().property("selectedFile").isEmpty()

    assert _wait_until(_select_first_entry)
    QMetaObject.invokeMethod(dialog.picker(), "accept")


def test_an_open_picker_gives_the_chosen_file(host, answer, tmp_path):
    chosen = tmp_path / "voice.json"
    chosen.write_text("{}", encoding="utf-8")
    seen: dict[str, Any] = {}

    def look_then_accept(dialog: Any) -> None:
        picker = dialog.picker()
        seen.update(
            folder=picker.property("currentFolder"), filters=picker.property("nameFilters"),
            saving=dialog.window.property("saving"),
        )
        _accept_only_file(dialog)

    answer(look_then_accept)
    result = dialogs.open_file_name(host, "Load Preset", str(tmp_path), ["JSON Files (*.json)", "All Files (*.*)"])

    assert result is not None and Path(result) == chosen
    assert Path(seen["folder"].toLocalFile()) == tmp_path
    assert seen["filters"] == ["JSON Files (*.json)", "All Files (*.*)"]
    assert seen["saving"] is False


def test_a_save_picker_proposes_the_path_and_gives_it_back(host, answer, tmp_path):
    proposed = tmp_path / "support.json"
    answer(lambda dialog: QMetaObject.invokeMethod(dialog.picker(), "accept"))
    result = dialogs.save_file_name(host, "Export Diagnostics", str(proposed), ["JSON Files (*.json)"])
    assert result is not None and Path(result) == proposed


@pytest.mark.parametrize("saving", [False, True], ids=["open", "save"])
def test_a_cancelled_picker_gives_none(host, answer, tmp_path, saving):
    answer(lambda dialog: QMetaObject.invokeMethod(dialog.picker(), "reject"))
    if saving:
        result = dialogs.save_file_name(host, "Export", str(tmp_path / "a.json"), ["All Files (*)"])
    else:
        result = dialogs.open_file_name(host, "Load", str(tmp_path), ["All Files (*)"])
    assert result is None


def test_closing_the_picker_window_cancels(host, answer, tmp_path):
    answer(lambda dialog: dialog.window.close())
    assert dialogs.open_file_name(host, "Load", str(tmp_path), ["All Files (*)"]) is None


# ---- the plain fallback --------------------------------------------------------------------


def test_plain_mode_uses_a_widget_box_with_the_same_buttons_default_and_escape(host, monkeypatch):
    seen: dict[str, Any] = {}

    def wait(box: QDialog | Any) -> int:
        assert isinstance(box, QMessageBox)
        seen.update(
            buttons=[b.text() for b in box.buttons()], default=box.defaultButton().text(),
            escape=box.escapeButton().text(), format=box.textFormat(), text=box.text(),
        )
        box.checkBox().setChecked(True)
        next(b for b in box.buttons() if b.text() == "Quit").click()
        return 0

    monkeypatch.setattr(dialogs, "_wait", wait)
    box = dialogs.MessageDialog(
        host, "Quit", "Quit <now>?", ("Quit", "Cancel"), default="Cancel", check="Don't ask again",
        plain=True,
    )
    assert box.exec() == "Quit" and box.checked
    assert sorted(seen["buttons"]) == ["Cancel", "Quit"]
    assert (seen["default"], seen["escape"]) == ("Cancel", "Cancel")
    assert (seen["format"], seen["text"]) == (Qt.TextFormat.PlainText, "Quit <now>?")


def test_a_window_whose_quick_view_failed_gets_plain_dialogs(host, monkeypatch):
    shown: list[str] = []

    def wait(box: QDialog | Any) -> int:
        shown.append(type(box).__name__)
        return 0

    monkeypatch.setattr(dialogs, "_wait", wait)
    child = QWindow()
    child.setTransientParent(host)
    host.__dict__["quick_view_failure"] = "no OpenGL"
    try:
        assert dialogs.question(child, "Question", "Go on?") == "No"
        assert dialogs.get_text(child, "Name", "Name:") is None
        assert dialogs.open_file_name(child, "Load", ".", ["All Files (*)"]) is None
    finally:
        del host.__dict__["quick_view_failure"]
        child.deleteLater()
    assert shown == ["QMessageBox", "QInputDialog", "QFileDialog"]


_PLAIN_KINDS = {
    "message": lambda parent: dialogs.question(parent, "Quit", "Quit now?"),
    "prompt": lambda parent: dialogs.get_text(parent, "Name", "Name:"),
    "picker": lambda parent: dialogs.save_file_name(parent, "Export", "support.json", ["All Files (*)"]),
}


@pytest.mark.parametrize("kind", list(_PLAIN_KINDS))
def test_close_all_closes_an_open_plain_dialog_unanswered(host, monkeypatch, kind):
    # Tray Quit over the error screen: a plain box left open would outlive the quit.
    visible: list[bool] = []

    def wait(box: QDialog | Any) -> int:
        box.show()
        dialogs.close_all()
        visible.append(box.isVisible())
        return box.result()

    monkeypatch.setattr(dialogs, "_wait", wait)
    host.__dict__["quick_view_failure"] = "no OpenGL"
    try:
        result = _PLAIN_KINDS[kind](host)
    finally:
        del host.__dict__["quick_view_failure"]
    assert visible == [False]
    assert result == ("No" if kind == "message" else None)
    assert dialogs._open_dialogs == []


def test_a_dialog_whose_qml_does_not_load_is_a_plain_box_and_the_log_says_why(
    host, monkeypatch, caplog
):
    shown: list[str] = []

    def wait(box: QDialog | Any) -> int:
        shown.append(type(box).__name__)
        return 0

    monkeypatch.setattr(dialogs, "_wait", wait)
    monkeypatch.setattr(dialogs.MessageDialog, "SOURCE", "MissingMessageWindow.qml")
    caplog.set_level(logging.WARNING)

    assert dialogs.question(host, "Question", "Go on?") == "No"

    assert shown == ["QMessageBox"]
    assert any(
        record.levelno >= logging.ERROR and "MissingMessageWindow.qml" in record.getMessage()
        for record in caplog.records
    )
    assert dialogs._open_dialogs == []


def test_close_all_ends_a_picker_whose_own_window_never_showed(host, qapp, tmp_path):
    # The system picker leaves the dialog's window hidden; closing a window that never
    # showed sends it no close, so the picker itself has to be ended.
    picker = dialogs.FilePicker(host, "Load", str(tmp_path), ["All Files (*)"], saving=False)
    window = picker._ensure_window()
    file_dialog = picker.picker()
    file_dialog.setProperty("parentWindow", window)
    QMetaObject.invokeMethod(file_dialog, "open")
    try:
        assert not window.isVisible() and file_dialog.property("visible")

        dialogs.close_all()
        qapp.processEvents()

        assert not file_dialog.property("visible")
        assert dialogs._open_dialogs == []
    finally:
        window.close()
        window.deleteLater()


def test_a_picker_not_yet_shown_has_no_file_dialog_to_give(host, tmp_path):
    picker = dialogs.FilePicker(host, "Load", str(tmp_path), ["All Files (*)"], saving=False)
    with pytest.raises(RuntimeError):
        picker.picker()


def test_a_setup_dialog_opens_when_no_screen_is_known(qapp, monkeypatch):
    dialog = SceneDialog(None, "Setup")
    monkeypatch.setattr(dialog, "screen", lambda: None)
    monkeypatch.setattr(QGuiApplication, "primaryScreen", staticmethod(lambda: None))
    try:
        dialog.show()
        assert dialog.isVisible()
    finally:
        dialog.hide()
        dialog.deleteLater()


def test_only_the_dialog_service_uses_the_widget_dialogs():
    """Every message, prompt and picker goes through ``dialogs`` and its tests' seam."""
    package = Path(dialogs.__file__).parents[1]
    widget_dialogs = {"QMessageBox", "QInputDialog", "QFileDialog"}
    users = []
    for source in package.rglob("*.py"):
        if source == Path(dialogs.__file__):
            continue
        names = {
            node.id if isinstance(node, ast.Name) else node.attr
            for node in ast.walk(ast.parse(source.read_text(encoding="utf-8")))
            if isinstance(node, (ast.Name, ast.Attribute))
        } | {
            alias.name
            for node in ast.walk(ast.parse(source.read_text(encoding="utf-8")))
            if isinstance(node, ast.ImportFrom)
            for alias in node.names
        }
        if names & widget_dialogs:
            users.append(source.relative_to(package).as_posix())
    assert users == []
