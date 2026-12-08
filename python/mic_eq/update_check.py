"""Lightweight, non-blocking GitHub release update check for AudioForge."""

from __future__ import annotations

import http.client
import json
import logging
import os
import re
import sys
import threading
import urllib.error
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


def _qt_get_bytes(
    url: str,
    *,
    headers: dict[str, str],
    timeout: float,
    max_bytes: int,
) -> bytes:
    """GET through Qt Network: Windows' Schannel TLS and system proxy settings, no OpenSSL.

    Runs a private event loop, so it is safe to call from the update-check worker thread.
    """
    from PySide6.QtCore import QEventLoop, QUrl
    from PySide6.QtNetwork import (
        QNetworkAccessManager,
        QNetworkProxyFactory,
        QNetworkReply,
        QNetworkRequest,
    )

    QNetworkProxyFactory.setUseSystemConfiguration(True)
    manager = QNetworkAccessManager()
    request = QNetworkRequest(QUrl(url))
    for key, value in headers.items():
        request.setRawHeader(key.encode("ascii"), value.encode("ascii"))
    request.setTransferTimeout(max(1, int(timeout * 1000)))
    reply = manager.get(request)
    too_large = False

    def _on_progress(received: int, _total: int) -> None:
        nonlocal too_large
        if received > max_bytes:
            too_large = True
            reply.abort()

    loop = QEventLoop()
    reply.downloadProgress.connect(_on_progress)
    reply.finished.connect(loop.quit)
    if not reply.isFinished():
        loop.exec()
    if too_large:
        raise OSError(f"Response larger than {max_bytes} bytes")
    if reply.error() != QNetworkReply.NetworkError.NoError:
        raise OSError(reply.errorString())
    return bytes(reply.read(max_bytes).data())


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
    # The Windows bundle ships no OpenSSL; Linux bundles keep Python's ssl module.
    if sys.platform == "win32":
        return _qt_get_bytes(url, headers=headers, timeout=timeout, max_bytes=max_bytes)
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
