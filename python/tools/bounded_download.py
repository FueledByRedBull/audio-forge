"""Download one HTTPS file from an allowed set of hosts, with a hard size cap."""

from __future__ import annotations

import hashlib
import http.client
import os
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Collection
from pathlib import Path

CHUNK_BYTES = 1024 * 1024
USER_AGENT = "AudioForge-release-assets"
RETRYABLE_HTTP_STATUS = frozenset({502, 503, 504})
DEFAULT_MAX_ATTEMPTS = 3
RETRY_BACKOFF_SECONDS = 1.0


def _is_retryable_error(exc: BaseException) -> bool:
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in RETRYABLE_HTTP_STATUS
    if isinstance(exc, ssl.SSLError):
        return False
    if isinstance(exc, urllib.error.URLError):
        reason = exc.reason
        if isinstance(reason, ssl.SSLError):
            return False
        return isinstance(reason, (ConnectionResetError, TimeoutError, OSError))
    return isinstance(exc, (ConnectionResetError, http.client.IncompleteRead, TimeoutError))


def is_allowed_https_url(url: str, hosts: Collection[str]) -> bool:
    """Whether *url* is plain HTTPS to one of *hosts*, without credentials or a fragment."""

    parsed = urllib.parse.urlsplit(url)
    return not (
        parsed.scheme != "https"
        or parsed.hostname not in hosts
        or parsed.username is not None
        or parsed.password is not None
        or parsed.port not in {None, 443}
        or parsed.fragment
    )


class NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        return None


def allowed_host_redirects(hosts: Collection[str], refusal: str) -> type[urllib.request.HTTPRedirectHandler]:
    """A redirect handler that follows only redirects to *hosts* and raises *refusal* otherwise."""

    class AllowedHostRedirectHandler(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
            target = urllib.parse.urljoin(req.full_url, newurl)
            if not is_allowed_https_url(target, hosts):
                raise ValueError(refusal)
            return super().redirect_request(req, fp, code, msg, headers, target)

    return AllowedHostRedirectHandler


def download(
    url: str,
    destination: Path,
    *,
    hosts: Collection[str],
    max_bytes: int,
    timeout: float,
    refusal: str,
    too_large: str,
    follow_redirects: bool = False,
    exclusive: bool = False,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    retry_backoff_seconds: float = RETRY_BACKOFF_SECONDS,
) -> tuple[int, str]:
    """Write *url* to *destination* and return its byte count and SHA-256.

    The URL, and with *follow_redirects* every redirect and the final URL, must
    be HTTPS on one of *hosts*; without it a redirect is an error. More than
    *max_bytes* raises RuntimeError(*too_large*). With *exclusive* the
    destination must not exist yet. Transient HTTP 502/503/504 and non-SSL
    transport errors are retried up to *max_attempts* times with exponential
    backoff starting at *retry_backoff_seconds*. Nothing is left at *destination*
    on failure. Callers still verify the bytes against a pinned hash.
    """

    if not is_allowed_https_url(url, hosts):
        raise ValueError(refusal)
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    if retry_backoff_seconds < 0:
        raise ValueError("retry_backoff_seconds must be non-negative")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    handler = allowed_host_redirects(hosts, refusal) if follow_redirects else NoRedirectHandler
    opener = urllib.request.build_opener(handler)
    for attempt in range(1, max_attempts + 1):
        digest = hashlib.sha256()
        byte_count = 0
        opened_destination = False
        try:
            with opener.open(request, timeout=timeout) as response, destination.open(
                "xb" if exclusive else "wb"
            ) as output:
                opened_destination = True
                if follow_redirects and not is_allowed_https_url(response.geturl(), hosts):
                    raise ValueError(refusal)
                for chunk in iter(lambda: response.read(CHUNK_BYTES), b""):
                    byte_count += len(chunk)
                    if byte_count > max_bytes:
                        raise RuntimeError(too_large)
                    output.write(chunk)
                    digest.update(chunk)
                output.flush()
                os.fsync(output.fileno())
            return byte_count, digest.hexdigest()
        except BaseException as exc:
            if opened_destination:
                destination.unlink(missing_ok=True)
            if attempt < max_attempts and _is_retryable_error(exc):
                time.sleep(retry_backoff_seconds * (2 ** (attempt - 1)))
                continue
            raise
    raise AssertionError("unreachable")
