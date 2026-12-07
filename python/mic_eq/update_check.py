"""Lightweight, non-blocking GitHub release update check for AudioForge."""

from __future__ import annotations

import ctypes
import http.client
import json
import logging
import math
import os
import re
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import ssl

logger = logging.getLogger(__name__)

GITHUB_REPO = "FueledByRedBull/audio-forge"
RELEASES_API_URL = f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest"
RELEASES_PAGE_URL = f"https://github.com/{GITHUB_REPO}/releases/latest"
DEFAULT_TIMEOUT_S = 4.0
MAX_RESPONSE_BYTES = 524_288

_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:(?:rc(?P<pep_rc>[1-9]\d*))|(?:-rc\.(?P<cargo_rc>[1-9]\d*))|(?:-(?P<prerelease>[0-9A-Za-z][0-9A-Za-z.-]*)))?"
    r"(?:\+.*)?$"
)
_LINUX_CA_BUNDLES = (
    "/etc/ssl/certs/ca-certificates.crt",
    "/etc/pki/tls/certs/ca-bundle.crt",
    "/etc/ssl/ca-bundle.pem",
    "/etc/ssl/cert.pem",
)


@dataclass(frozen=True)
class ReleaseInfo:
    tag: str
    version: tuple[int, int, int]
    url: str


@dataclass(frozen=True)
class UpdateCheckResult:
    """Outcome of a GitHub update check: ``update``, ``up_to_date``, or ``error``."""

    status: str
    release: ReleaseInfo | None = None
    error: str = ""


_PrereleasePart = tuple[int, int, str]
_VersionKey = tuple[int, int, int, int, tuple[_PrereleasePart, ...]]


def _parse_prerelease_parts(raw: str) -> tuple[_PrereleasePart, ...]:
    parts: list[_PrereleasePart] = []
    for token in raw.split("."):
        if token.isdigit():
            # Numeric identifiers sort numerically and below alphanumeric ones (SemVer 2.0).
            parts.append((0, int(token), ""))
        else:
            parts.append((1, 0, token))
    return tuple(parts)


def _parse_version_key(text: str) -> _VersionKey | None:
    match = _VERSION_RE.match(text.strip())
    if match is None:
        return None
    major = int(match.group("major"))
    minor = int(match.group("minor"))
    patch = int(match.group("patch"))
    rc_str = match.group("pep_rc") or match.group("cargo_rc")
    generic_pre = match.group("prerelease")
    if rc_str is not None:
        # Normalize PEP 440 `1.25.0rc1` and SemVer `v1.25.0-rc.1` identically
        # with numeric RC comparison (`rc.10 > rc.9`).
        return (major, minor, patch, 0, ((1, 0, "rc"), (0, int(rc_str), "")))
    if generic_pre:
        return (major, minor, patch, 0, _parse_prerelease_parts(generic_pre))
    # Final releases (1) sort above prereleases (0) of the same major.minor.patch.
    return (major, minor, patch, 1, ())


def parse_version(text: str) -> tuple[int, int, int] | None:
    """Parse ``v1.25.0`` or ``1.25.0`` into ``(1, 25, 0)``, or None if invalid."""
    key = _parse_version_key(text)
    if key is None:
        return None
    return (key[0], key[1], key[2])


def is_newer_version(latest: str, current: str) -> bool:
    """Return True only when both versions parse and ``latest`` > ``current``."""
    latest_v = _parse_version_key(latest)
    current_v = _parse_version_key(current)
    if latest_v is None or current_v is None:
        return False
    return latest_v > current_v


_WINHTTP_ACCESS_TYPE_DEFAULT_PROXY = 0
_WINHTTP_ACCESS_TYPE_NAMED_PROXY = 3
_WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY = 4
_WINHTTP_FLAG_SECURE = 0x00800000
_WINHTTP_OPTION_REDIRECT_POLICY = 88
_WINHTTP_OPTION_REDIRECT_POLICY_DISALLOW_HTTPS_TO_HTTP = 0x1
_WINHTTP_ADDREQ_FLAG_ADD = 0x20000000
_WINHTTP_ADDREQ_FLAG_REPLACE = 0x80000000
_WINHTTP_QUERY_STATUS_CODE = 19
_WINHTTP_QUERY_FLAG_NUMBER = 0x20000000
_ERROR_INVALID_PARAMETER = 87
_WINHTTP_READ_CHUNK_BYTES = 65_536

_winhttp_dll: object | None = None
_winhttp_lock = threading.Lock()


def _ssl_context() -> ssl.SSLContext:
    """Build a verified HTTPS context, falling back to system CA bundles on frozen Linux."""
    import ssl

    context = ssl.create_default_context()
    if sys.platform.startswith("linux") and not os.environ.get("SSL_CERT_FILE"):
        default_paths = ssl.get_default_verify_paths()
        if not (default_paths.cafile and os.path.isfile(default_paths.cafile)):
            for candidate in _LINUX_CA_BUNDLES:
                if os.path.isfile(candidate):
                    context.load_verify_locations(cafile=candidate)
                    break
    return context


def _configure_winhttp(dll: object) -> object:
    """Attach explicit ctypes signatures so 64-bit HINTERNET handles are never truncated."""
    c_void_p = ctypes.c_void_p
    c_wchar_p = ctypes.c_wchar_p
    c_uint32 = ctypes.c_uint32
    c_uint16 = ctypes.c_uint16
    c_int = ctypes.c_int
    c_size_t = ctypes.c_size_t

    dll.WinHttpOpen.argtypes = [c_wchar_p, c_uint32, c_wchar_p, c_wchar_p, c_uint32]  # type: ignore[attr-defined]
    dll.WinHttpOpen.restype = c_void_p  # type: ignore[attr-defined]

    dll.WinHttpSetTimeouts.argtypes = [c_void_p, c_int, c_int, c_int, c_int]  # type: ignore[attr-defined]
    dll.WinHttpSetTimeouts.restype = c_int  # type: ignore[attr-defined]

    dll.WinHttpConnect.argtypes = [c_void_p, c_wchar_p, c_uint16, c_uint32]  # type: ignore[attr-defined]
    dll.WinHttpConnect.restype = c_void_p  # type: ignore[attr-defined]

    dll.WinHttpOpenRequest.argtypes = [  # type: ignore[attr-defined]
        c_void_p,
        c_wchar_p,
        c_wchar_p,
        c_wchar_p,
        c_wchar_p,
        c_void_p,
        c_uint32,
    ]
    dll.WinHttpOpenRequest.restype = c_void_p  # type: ignore[attr-defined]

    dll.WinHttpSetOption.argtypes = [c_void_p, c_uint32, c_void_p, c_uint32]  # type: ignore[attr-defined]
    dll.WinHttpSetOption.restype = c_int  # type: ignore[attr-defined]

    dll.WinHttpAddRequestHeaders.argtypes = [c_void_p, c_wchar_p, c_uint32, c_uint32]  # type: ignore[attr-defined]
    dll.WinHttpAddRequestHeaders.restype = c_int  # type: ignore[attr-defined]

    dll.WinHttpSendRequest.argtypes = [  # type: ignore[attr-defined]
        c_void_p,
        c_wchar_p,
        c_uint32,
        c_void_p,
        c_uint32,
        c_uint32,
        c_size_t,
    ]
    dll.WinHttpSendRequest.restype = c_int  # type: ignore[attr-defined]

    dll.WinHttpReceiveResponse.argtypes = [c_void_p, c_void_p]  # type: ignore[attr-defined]
    dll.WinHttpReceiveResponse.restype = c_int  # type: ignore[attr-defined]

    dll.WinHttpQueryHeaders.argtypes = [  # type: ignore[attr-defined]
        c_void_p,
        c_uint32,
        c_wchar_p,
        c_void_p,
        c_void_p,
        c_void_p,
    ]
    dll.WinHttpQueryHeaders.restype = c_int  # type: ignore[attr-defined]

    dll.WinHttpQueryDataAvailable.argtypes = [c_void_p, c_void_p]  # type: ignore[attr-defined]
    dll.WinHttpQueryDataAvailable.restype = c_int  # type: ignore[attr-defined]

    dll.WinHttpReadData.argtypes = [c_void_p, c_void_p, c_uint32, c_void_p]  # type: ignore[attr-defined]
    dll.WinHttpReadData.restype = c_int  # type: ignore[attr-defined]

    dll.WinHttpCloseHandle.argtypes = [c_void_p]  # type: ignore[attr-defined]
    dll.WinHttpCloseHandle.restype = c_int  # type: ignore[attr-defined]

    return dll


def _load_winhttp() -> object:
    global _winhttp_dll
    if _winhttp_dll is not None:
        return _winhttp_dll
    with _winhttp_lock:
        if _winhttp_dll is None:
            win_dll = getattr(ctypes, "WinDLL", None)
            if win_dll is None:
                raise OSError("WinHTTP is only available on Windows")
            _winhttp_dll = _configure_winhttp(win_dll("winhttp", use_last_error=True))
    return _winhttp_dll


def _winhttp_last_error() -> int:
    getter: Callable[[], int] | None = getattr(ctypes, "get_last_error", None)
    return getter() if getter is not None else 0


def _winhttp_error(step: str) -> OSError:
    code = _winhttp_last_error()
    return OSError(code, f"{step} failed (WinHTTP error {code})")


def _host_bypasses_proxy(hostname: str, no_proxy: str) -> bool:
    """Return True when ``hostname`` matches a comma-separated ``no_proxy`` entry."""
    host = hostname.strip().lower().rstrip(".")
    for raw_entry in no_proxy.split(","):
        entry = raw_entry.strip().lower()
        if not entry:
            continue
        if entry == "*":
            return True
        if ":" in entry and not entry.startswith("["):
            entry = entry.rsplit(":", 1)[0]
        entry = entry.lstrip(".").rstrip(".")
        if host == entry or host.endswith(f".{entry}"):
            return True
    return False


def _resolve_winhttp_proxy(scheme: str, hostname: str) -> str | None:
    """Honor explicit process-level proxy env vars (e.g. https_proxy/no_proxy) for WinHTTP."""
    proxies = urllib.request.getproxies_environment()
    raw = proxies.get(scheme) or proxies.get("all")
    if not raw or _host_bypasses_proxy(hostname, proxies.get("no", "")):
        return None
    raw = raw.strip()
    if not raw or any(ch in raw for ch in ("\r", "\n")) or not raw.isascii():
        raise ValueError(f"Invalid proxy URL: {raw!r}")
    parsed = urllib.parse.urlsplit(raw if "://" in raw else f"http://{raw}")
    if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Unsupported proxy URL: {raw!r}")
    proxy_host = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
    return f"{proxy_host}:{parsed.port}" if parsed.port is not None else proxy_host


def _winhttp_get_bytes(
    url: str,
    *,
    headers: dict[str, str],
    timeout: float,
    max_bytes: int,
    dll: object | None = None,
) -> bytes:
    """Perform a verified GET request via Windows' built-in WinHTTP stack (no OpenSSL)."""
    parsed = urllib.parse.urlsplit(url)
    scheme = parsed.scheme.lower()
    if scheme not in ("https", "http"):
        raise ValueError(f"Unsupported URL scheme: {parsed.scheme!r}")
    hostname = parsed.hostname
    if not hostname:
        raise ValueError(f"URL is missing a hostname: {url!r}")
    port = parsed.port if parsed.port is not None else (443 if scheme == "https" else 80)
    if not (1 <= port <= 65535):
        raise ValueError(f"Invalid port: {port}")
    object_name = (parsed.path or "/") + (f"?{parsed.query}" if parsed.query else "")

    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(f"Invalid timeout: {timeout!r}")
    if max_bytes <= 0:
        return b""

    user_agent = "AudioForge"
    extra_header_lines: list[str] = []
    for key, value in headers.items():
        if any(ch in key or ch in value for ch in ("\r", "\n")) or not (
            key.isascii() and value.isascii()
        ):
            raise ValueError(f"Invalid HTTP header: {key!r}")
        if key.lower() == "user-agent":
            user_agent = value
            continue
        extra_header_lines.append(f"{key}: {value}")
    header_block = "\r\n".join(extra_header_lines)

    winhttp: object = dll if dll is not None else _load_winhttp()
    timeout_ms = max(1, min(int(timeout * 1000), 2_147_483_647))
    named_proxy = _resolve_winhttp_proxy(scheme, hostname)

    h_session = None
    h_connect = None
    h_request = None
    try:
        if named_proxy is not None:
            h_session = winhttp.WinHttpOpen(  # type: ignore[attr-defined]
                user_agent,
                _WINHTTP_ACCESS_TYPE_NAMED_PROXY,
                named_proxy,
                "<local>",
                0,
            )
        else:
            h_session = winhttp.WinHttpOpen(  # type: ignore[attr-defined]
                user_agent,
                _WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
                None,
                None,
                0,
            )
            if not h_session and _winhttp_last_error() == _ERROR_INVALID_PARAMETER:
                h_session = winhttp.WinHttpOpen(  # type: ignore[attr-defined]
                    user_agent,
                    _WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
                    None,
                    None,
                    0,
                )
        if not h_session:
            raise _winhttp_error("WinHttpOpen")

        if not winhttp.WinHttpSetTimeouts(  # type: ignore[attr-defined]
            h_session, timeout_ms, timeout_ms, timeout_ms, timeout_ms
        ):
            raise _winhttp_error("WinHttpSetTimeouts")

        h_connect = winhttp.WinHttpConnect(h_session, hostname, port, 0)  # type: ignore[attr-defined]
        if not h_connect:
            raise _winhttp_error("WinHttpConnect")

        request_flags = _WINHTTP_FLAG_SECURE if scheme == "https" else 0
        h_request = winhttp.WinHttpOpenRequest(  # type: ignore[attr-defined]
            h_connect,
            "GET",
            object_name,
            None,
            None,
            None,
            request_flags,
        )
        if not h_request:
            raise _winhttp_error("WinHttpOpenRequest")

        redirect_policy = ctypes.c_uint32(
            _WINHTTP_OPTION_REDIRECT_POLICY_DISALLOW_HTTPS_TO_HTTP
        )
        if not winhttp.WinHttpSetOption(  # type: ignore[attr-defined]
            h_request,
            _WINHTTP_OPTION_REDIRECT_POLICY,
            ctypes.byref(redirect_policy),
            ctypes.sizeof(redirect_policy),
        ):
            raise _winhttp_error("WinHttpSetOption")

        if header_block and not winhttp.WinHttpAddRequestHeaders(  # type: ignore[attr-defined]
            h_request,
            header_block,
            len(header_block),
            _WINHTTP_ADDREQ_FLAG_ADD | _WINHTTP_ADDREQ_FLAG_REPLACE,
        ):
            raise _winhttp_error("WinHttpAddRequestHeaders")

        if not winhttp.WinHttpSendRequest(h_request, None, 0, None, 0, 0, 0):  # type: ignore[attr-defined]
            raise _winhttp_error("WinHttpSendRequest")

        if not winhttp.WinHttpReceiveResponse(h_request, None):  # type: ignore[attr-defined]
            raise _winhttp_error("WinHttpReceiveResponse")

        status_code = ctypes.c_uint32(0)
        status_size = ctypes.c_uint32(ctypes.sizeof(status_code))
        if not winhttp.WinHttpQueryHeaders(  # type: ignore[attr-defined]
            h_request,
            _WINHTTP_QUERY_STATUS_CODE | _WINHTTP_QUERY_FLAG_NUMBER,
            None,
            ctypes.byref(status_code),
            ctypes.byref(status_size),
            None,
        ):
            raise _winhttp_error("WinHttpQueryHeaders")

        if not (200 <= status_code.value < 300):
            raise OSError(f"HTTP {status_code.value}")

        out = bytearray()
        while len(out) < max_bytes:
            available = ctypes.c_uint32(0)
            if not winhttp.WinHttpQueryDataAvailable(  # type: ignore[attr-defined]
                h_request, ctypes.byref(available)
            ):
                raise _winhttp_error("WinHttpQueryDataAvailable")
            if available.value == 0:
                break
            to_read = min(
                available.value, max_bytes - len(out), _WINHTTP_READ_CHUNK_BYTES
            )
            buf = ctypes.create_string_buffer(to_read)
            bytes_read = ctypes.c_uint32(0)
            if not winhttp.WinHttpReadData(  # type: ignore[attr-defined]
                h_request, buf, to_read, ctypes.byref(bytes_read)
            ):
                raise _winhttp_error("WinHttpReadData")
            if bytes_read.value == 0:
                break
            out.extend(buf.raw[: bytes_read.value])
        return bytes(out)
    finally:
        if h_request:
            winhttp.WinHttpCloseHandle(h_request)  # type: ignore[attr-defined]
        if h_connect:
            winhttp.WinHttpCloseHandle(h_connect)  # type: ignore[attr-defined]
        if h_session:
            winhttp.WinHttpCloseHandle(h_session)  # type: ignore[attr-defined]


def _urllib_get_bytes(
    url: str,
    *,
    headers: dict[str, str],
    timeout: float,
    max_bytes: int,
) -> bytes:
    request = urllib.request.Request(url, headers=headers)
    context = _ssl_context() if url.lower().startswith("https://") else None
    with urllib.request.urlopen(request, timeout=timeout, context=context) as response:
        return bytes(response.read(max_bytes))


def _http_get_bytes(
    url: str,
    *,
    headers: dict[str, str],
    timeout: float,
    max_bytes: int,
) -> bytes:
    if sys.platform == "win32":
        return _winhttp_get_bytes(url, headers=headers, timeout=timeout, max_bytes=max_bytes)
    return _urllib_get_bytes(url, headers=headers, timeout=timeout, max_bytes=max_bytes)


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def should_check_now(
    last_checked_utc: str,
    *,
    min_interval_hours: float = 24.0,
    now: datetime | None = None,
) -> bool:
    """Return True when no check ran within ``min_interval_hours``."""
    raw = (last_checked_utc or "").strip()
    if not raw:
        return True
    try:
        previous = datetime.fromisoformat(raw)
        if previous.tzinfo is None:
            previous = previous.replace(tzinfo=timezone.utc)
    except ValueError:
        return True
    current = now if now is not None else datetime.now(timezone.utc)
    return (current - previous) >= timedelta(hours=min_interval_hours)


def fetch_latest_release(
    *,
    current_version: str,
    api_url: str = RELEASES_API_URL,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> ReleaseInfo | None:
    """Query GitHub's latest release endpoint; return ReleaseInfo only when newer."""
    result = check_for_update(
        current_version=current_version,
        api_url=api_url,
        timeout=timeout,
    )
    return result.release if result.status == "update" else None


def check_for_update(
    *,
    current_version: str,
    api_url: str = RELEASES_API_URL,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> UpdateCheckResult:
    """Query GitHub's latest release endpoint and classify the outcome."""
    if _parse_version_key(current_version) is None:
        return UpdateCheckResult(
            status="error",
            error=f"Unrecognized local version: {current_version!r}",
        )
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": f"AudioForge/{current_version}",
    }
    try:
        raw = _http_get_bytes(
            api_url,
            headers=headers,
            timeout=timeout,
            max_bytes=MAX_RESPONSE_BYTES,
        )
        payload = json.loads(raw.decode("utf-8", errors="replace"))
    except (OSError, urllib.error.URLError, http.client.HTTPException, ValueError) as exc:
        logger.debug("Update check skipped/failed: %s", exc)
        return UpdateCheckResult(status="error", error=str(exc))

    if not isinstance(payload, dict):
        return UpdateCheckResult(status="error", error="Unexpected GitHub API response")
    if payload.get("draft") or payload.get("prerelease"):
        return UpdateCheckResult(status="up_to_date")
    tag = str(payload.get("tag_name") or "").strip()
    version = parse_version(tag)
    if version is None:
        return UpdateCheckResult(status="error", error=f"Unrecognized release tag: {tag!r}")
    url = str(payload.get("html_url") or RELEASES_PAGE_URL).strip()
    if not url.startswith(f"https://github.com/{GITHUB_REPO}/"):
        url = RELEASES_PAGE_URL
    info = ReleaseInfo(tag=tag, version=version, url=url)
    if is_newer_version(info.tag, current_version):
        return UpdateCheckResult(status="update", release=info)
    return UpdateCheckResult(status="up_to_date", release=info)


def should_auto_check() -> bool:
    """Never fire unsolicited network calls during pytest or headless offscreen runs."""
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return False
    if os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen":
        return False
    if os.environ.get("AUDIOFORGE_DISABLE_UPDATE_CHECK") == "1":
        return False
    return True


def check_for_update_async(
    current_version: str,
    on_result: Callable[[UpdateCheckResult], None],
    *,
    force: bool = False,
) -> bool:
    """Check for a newer release on a daemon thread and invoke ``on_result``.

    Returns True if a background check thread was launched, False if skipped.
    """
    if not force and not should_auto_check():
        return False

    def _worker() -> None:
        try:
            result = check_for_update(current_version=current_version)
        except Exception as exc:
            logger.debug("Unexpected update check error: %s", exc, exc_info=True)
            result = UpdateCheckResult(status="error", error=str(exc))
        # Always notify the caller so background checks can persist the 24-hour
        # throttle stamp on `up_to_date`, apply error backoff, and clear in-flight state.
        on_result(result)

    threading.Thread(target=_worker, name="audioforge-update-check", daemon=True).start()
    return True
