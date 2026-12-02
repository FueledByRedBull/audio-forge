# The UI is QML end to end; QtWidgets stays only for the tray and the renderer-failure screen

Date: 2026-12-02

**Decision:** every window and dialog is a `QQuickView` (`QQuickWindow`) loaded
by a QML engine, not a `QMainWindow` or `QDialog` holding a `QQuickWidget`.
Message boxes, the preset-name prompt and file pickers are QML (`QtQuick.Dialogs`
for files) behind one Python dialog service, which keeps the synchronous call
shape the flows already use by running a local event loop, as `QDialog.exec()`
did. Window shortcuts are QML `Shortcut`s. `Main.qml` is split into page,
inspector and control components.

QtWidgets remains in exactly two places, and a test fails on any other import:

- the system tray (`QSystemTrayIcon` and its menu), which is why the app still
  creates a `QApplication`;
- the screen shown when Qt Quick cannot render at all, which by definition cannot
  be QML.

Both need dialogs that do not depend on Qt Quick, so the dialog service keeps a
plain path (`QMessageBox`, `QInputDialog`, `QFileDialog`): over the failure
screen, and with `plain=True` for the startup notices shown before a QML engine
exists. `widget_style.py` styles these and the tray menu. The allowlist test
therefore names four modules: `tray.py`, `quick_error_screen.py`,
`widget_style.py` and `dialogs.py`. The Help menu's "About Qt" box is dropped
rather than rebuilt in QML; About and Help > Licenses already name Qt, PySide6
and their terms.

**Why:** the content was already QML; the widget hosts added a second toolkit,
the `QQuickWidget` offscreen render path, stylesheets nobody sees and about 50
static `QMessageBox`/`QFileDialog` calls. On Windows the only Qt tray is the
widget one: `Qt.labs.platform`'s `SystemTrayIcon` has no native Windows backend
and falls back to QtWidgets under `QApplication` anyway (Qt 6 docs), and it is an
unsupported labs API. Writing our own `Shell_NotifyIcon` tray in ctypes would
trade a stable Qt class for code we maintain. The failure screen has to work when
the scene graph does not, so it cannot be a QML scene.

**Alternatives:** remove QtWidgets entirely with a hand-written Win32 tray
(rejected above); `Qt.labs.platform` tray (still pulls in QtWidgets on Windows);
keep the widget hosts (the status quo this replaces); async rewrite of every
dialog flow to callbacks (larger change for the same behaviour).
