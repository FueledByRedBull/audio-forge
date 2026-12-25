# jeepney is a Linux-only dependency; Windows type checks run without it.
# pyright: reportMissingImports=false
"""Open the D-Bus session bus, and report a missing bus as an ordinary OSError."""

from __future__ import annotations

from jeepney.io.blocking import DBusConnection, open_dbus_connection

from .. import mic_eq_core


def open_session_bus() -> DBusConnection:
    """Connect to the session bus; no usable bus raises OSError.

    jeepney reads DBUS_SESSION_BUS_ADDRESS itself and fails with KeyError when it is
    unset, as it is on a login from a console, ssh or sudo. libdbus then tries the
    bus the login manager runs at $XDG_RUNTIME_DIR/bus, so this does too.
    """

    address = mic_eq_core.resolve_dbus_session_bus_address() or ""
    try:
        return open_dbus_connection(address)
    except (ValueError, RuntimeError) as error:
        # jeepney's complaint about an empty address or one it has no transport for;
        # a socket that is missing or refuses already raises an OSError.
        raise ConnectionError(f"no usable session bus: {error}") from error
