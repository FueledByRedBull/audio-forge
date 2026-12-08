"""What the desktop says about motion and contrast, and when it changes.

On Linux a setting is read from the XDG settings portal, then GTK's settings file, then Qt;
the first that knows answers, and each answers ``None`` when it does not. A desktop that
cannot be asked (no session bus, no portal, a slow or broken reply) reads as "no preference",
so a failure never turns an accommodation on. Windows is read in ``theme``; this module only
tells it when to look again.
"""

from __future__ import annotations

from collections.abc import Callable
import configparser
import ctypes
import os
from pathlib import Path
import sys
from typing import Any

from PySide6.QtCore import (
    QAbstractNativeEventFilter,
    QCoreApplication,
    QObject,
    QTimer,
    Signal,
    Slot,
)
from PySide6.QtGui import QGuiApplication

PORTAL_SERVICE = "org.freedesktop.portal.Desktop"
PORTAL_PATH = "/org/freedesktop/portal/desktop"
SETTINGS_INTERFACE = "org.freedesktop.portal.Settings"
APPEARANCE_NAMESPACE = "org.freedesktop.appearance"
INTERFACE_NAMESPACE = "org.gnome.desktop.interface"
CONTRAST_KEY = "contrast"
REDUCED_MOTION_KEY = "reduced-motion"
ANIMATIONS_KEY = "enable-animations"
# A portal that does not answer this fast is treated as absent: the UI thread waits for it.
PORTAL_TIMEOUT_MS = 250
# One toggle in the desktop's settings can send several signals; they refresh once.
REFRESH_DELAY_MS = 100
WM_SETTINGCHANGE = 0x001A
_UNKNOWN_METHOD = "org.freedesktop.DBus.Error.UnknownMethod"

# Cached portal replies while a live SystemPreferenceWatcher is subscribed to SettingChanged,
# so opening dialogs never repeats blocking D-Bus round trips on the UI thread.
_portal_cache: dict[tuple[str, str], Any] = {}
_portal_cache_active = False


def clear_portal_cache() -> None:
    """Drop cached Linux portal replies so the next read asks the desktop again."""
    _portal_cache.clear()


def _read_portal(namespace: str, key: str) -> Any | None:
    if not _portal_cache_active:
        return portal_setting(namespace, key)
    entry = (namespace, key)
    if entry not in _portal_cache:
        _portal_cache[entry] = portal_setting(namespace, key)
    return _portal_cache[entry]


def _plain(value: Any) -> Any:
    """``value`` without the D-Bus variants around it (``Read`` wraps its answer in a second one)."""

    from PySide6.QtDBus import QDBusVariant

    while isinstance(value, QDBusVariant):
        value = value.variant()
    return value


def portal_setting(namespace: str, key: str) -> Any | None:
    """The portal's value for ``namespace`` and ``key``, or ``None`` when it gives none."""

    try:
        from PySide6.QtDBus import QDBus, QDBusConnection, QDBusMessage

        bus = QDBusConnection.sessionBus()
        if not bus.isConnected():
            return None
        # ReadOne is the current call; version 1 portals have Read, which wraps the value once more.
        for method in ("ReadOne", "Read"):
            message = QDBusMessage.createMethodCall(PORTAL_SERVICE, PORTAL_PATH, SETTINGS_INTERFACE, method)
            message.setArguments([namespace, key])
            reply = bus.call(message, QDBus.CallMode.Block, PORTAL_TIMEOUT_MS)
            if reply.type() == QDBusMessage.MessageType.ReplyMessage:
                arguments = reply.arguments()
                return _plain(arguments[0]) if arguments else None
            if reply.errorName() != _UNKNOWN_METHOD:
                return None
        return None
    except Exception:
        # Whatever went wrong while asking, the desktop expressed no preference.
        return None


def gtk_animations_enabled() -> bool | None:
    """``gtk-enable-animations`` from the user's GTK 4 or GTK 3 settings, else ``None``."""

    config_home = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    for version in ("gtk-4.0", "gtk-3.0"):
        parser = configparser.ConfigParser(interpolation=None)
        try:
            parser.read(config_home / version / "settings.ini", encoding="utf-8")
        except (OSError, UnicodeError, configparser.Error):
            continue
        value = parser.get("Settings", "gtk-enable-animations", fallback=None)
        if value is not None:
            return value.strip().lower() in {"1", "true", "yes", "on"}
    return None


def qt_high_contrast() -> bool | None:
    """Whether Qt's style hints report a high-contrast preference, or ``None`` without them."""

    try:
        from PySide6.QtCore import Qt

        app = QGuiApplication.instance()
        if app is None:
            return None
        return QGuiApplication.styleHints().accessibility().contrastPreference() == Qt.ContrastPreference.HighContrast
    except (AttributeError, RuntimeError):
        return None


def linux_reduced_motion() -> bool | None:
    """Whether the Linux desktop asks for reduced motion, or ``None`` when it does not say.

    Checks the standard XDG appearance ``reduced-motion`` preference (KDE and newer portals),
    then GNOME's ``enable-animations``, then GTK's settings file.
    """

    reduced = _read_portal(APPEARANCE_NAMESPACE, REDUCED_MOTION_KEY)
    # 0 is no preference, 1 is reduced motion; anything else is a value this does not know.
    if isinstance(reduced, int) and not isinstance(reduced, bool) and reduced in (0, 1):
        return reduced == 1
    animations = _read_portal(INTERFACE_NAMESPACE, ANIMATIONS_KEY)
    if isinstance(animations, bool):
        return not animations
    animations = gtk_animations_enabled()
    return None if animations is None else not animations


def linux_high_contrast() -> bool | None:
    """Whether the Linux desktop asks for more contrast, or ``None`` when it does not say."""

    contrast = _read_portal(APPEARANCE_NAMESPACE, CONTRAST_KEY)
    # 0 is no preference, 1 is more contrast; anything else is a value this does not know.
    if isinstance(contrast, int) and not isinstance(contrast, bool) and contrast in (0, 1):
        return contrast == 1
    return qt_high_contrast()


def portal_change_concerns_us(arguments: list[Any]) -> bool:
    """Whether a portal ``SettingChanged`` (namespace, key, value) is one of the settings read here."""

    try:
        return (str(arguments[0]), str(arguments[1])) in {
            (APPEARANCE_NAMESPACE, CONTRAST_KEY),
            (APPEARANCE_NAMESPACE, REDUCED_MOTION_KEY),
            (INTERFACE_NAMESPACE, ANIMATIONS_KEY),
        }
    except IndexError:
        # A signal that cannot be told apart is treated as ours; a refresh that finds nothing new is cheap.
        return True


class _PortalListener(QObject):
    """Emits ``changed`` when the portal reports a setting this app reads."""

    changed = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.listening = False
        try:
            from PySide6.QtCore import SLOT
            from PySide6.QtDBus import QDBusConnection

            bus = QDBusConnection.sessionBus()
            self.listening = bus.isConnected() and bus.connect(
                PORTAL_SERVICE, PORTAL_PATH, SETTINGS_INTERFACE, "SettingChanged", self,
                SLOT("on_setting_changed(QDBusMessage)"),  # pyright: ignore[reportArgumentType] - the stub says bytes, SLOT gives str
            )
        except Exception:
            self.listening = False

    def stop(self) -> None:
        """Unsubscribe from the portal signal."""
        if not self.listening:
            return
        self.listening = False
        try:
            from PySide6.QtCore import SLOT
            from PySide6.QtDBus import QDBusConnection

            bus = QDBusConnection.sessionBus()
            if bus.isConnected():
                bus.disconnect(
                    PORTAL_SERVICE, PORTAL_PATH, SETTINGS_INTERFACE, "SettingChanged", self,
                    SLOT("on_setting_changed(QDBusMessage)"),  # pyright: ignore[reportArgumentType] - the stub says bytes, SLOT gives str
                )
        except Exception:
            return

    @Slot("QDBusMessage")
    def on_setting_changed(self, message: Any) -> None:
        if portal_change_concerns_us(message.arguments()):
            clear_portal_cache()
            self.changed.emit()


class _SettingChangeFilter(QAbstractNativeEventFilter):
    """Reports Windows' WM_SETTINGCHANGE, which says an accessibility setting may have changed."""

    def __init__(self, on_change: Callable[[], None]) -> None:
        super().__init__()
        self._on_change = on_change

    def nativeEventFilter(self, event_type, message):
        if event_type in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
            from ctypes import wintypes

            if ctypes.cast(int(message), ctypes.POINTER(wintypes.MSG)).contents.message == WM_SETTINGCHANGE:
                self._on_change()
        return False, 0


class SystemPreferenceWatcher(QObject):
    """Calls ``on_change`` once, on the Qt thread, after the desktop's motion or contrast
    preferences may have changed: Windows' WM_SETTINGCHANGE, the portal's ``SettingChanged``
    and Qt's own contrast hint."""

    def __init__(self, on_change: Callable[[], object], parent: QObject | None = None) -> None:
        global _portal_cache_active
        super().__init__(parent)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(REFRESH_DELAY_MS)
        self._timer.timeout.connect(on_change)
        self._filter: _SettingChangeFilter | None = None
        self._portal: _PortalListener | None = None
        self._qt_hints_connected = False
        self._owns_cache = False
        app = QCoreApplication.instance()
        if sys.platform == "win32" and app is not None:
            self._filter = _SettingChangeFilter(self.schedule)
            app.installNativeEventFilter(self._filter)
        elif sys.platform.startswith("linux"):
            self._portal = _PortalListener(self)
            self._portal.changed.connect(self.schedule)
            if self._portal.listening:
                clear_portal_cache()
                _portal_cache_active = True
                self._owns_cache = True
        self._watch_qt_hints()

    def stop(self) -> None:
        """Stop watching, disconnect signals, and drop any refresh that is waiting."""
        global _portal_cache_active
        self._timer.stop()
        app = QCoreApplication.instance()
        if app is not None and self._filter is not None:
            app.removeNativeEventFilter(self._filter)
            self._filter = None
        if self._portal is not None:
            try:
                self._portal.changed.disconnect(self.schedule)
            except (RuntimeError, TypeError):
                pass
            self._portal.stop()
            self._portal = None
        if self._owns_cache:
            _portal_cache_active = False
            clear_portal_cache()
            self._owns_cache = False
        if self._qt_hints_connected:
            self._qt_hints_connected = False
            try:
                if QGuiApplication.instance() is not None:
                    QGuiApplication.styleHints().accessibility().contrastPreferenceChanged.disconnect(self.schedule)
            except (AttributeError, RuntimeError, TypeError):
                pass

    def _watch_qt_hints(self) -> None:
        try:
            if QGuiApplication.instance() is not None:
                QGuiApplication.styleHints().accessibility().contrastPreferenceChanged.connect(self.schedule)
                self._qt_hints_connected = True
        except (AttributeError, RuntimeError):
            return

    @Slot()
    def schedule(self) -> None:
        """Refresh soon; asked again before then, still once."""
        self._timer.start()


def watch_system_preferences(on_change: Callable[[], object]) -> SystemPreferenceWatcher:
    """Start watching; keep the result for as long as the app runs."""

    return SystemPreferenceWatcher(on_change)
