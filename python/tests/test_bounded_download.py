"""The shared bounded downloader."""

from __future__ import annotations

import hashlib
import http.client
import io
import ssl
import time
import urllib.error
import urllib.request

import pytest

import bounded_download

HOSTS = frozenset({"allowed.example"})
URL = "https://allowed.example/file.bin"


class _Response(io.BytesIO):
    def __init__(self, payload: bytes, url: str = URL) -> None:
        super().__init__(payload)
        self._url = url

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def geturl(self) -> str:
        return self._url


def _serve(monkeypatch, payload: bytes, url: str = URL) -> list[object]:
    handlers: list[object] = []

    class Opener:
        def open(self, request, timeout):
            return _Response(payload, url)

    def build_opener(*given):
        handlers.extend(given)
        return Opener()

    monkeypatch.setattr(urllib.request, "build_opener", build_opener)
    return handlers


def _download(destination, **overrides):
    options = {
        "hosts": HOSTS, "max_bytes": 100, "timeout": 5,
        "refusal": "host refused", "too_large": "payload too large",
    }
    options.update(overrides)
    return bounded_download.download(URL, destination, **options)


def test_download_returns_the_byte_count_and_sha256_of_what_it_wrote(tmp_path, monkeypatch):
    _serve(monkeypatch, b"payload")
    destination = tmp_path / "file.bin"

    assert _download(destination) == (7, hashlib.sha256(b"payload").hexdigest())
    assert destination.read_bytes() == b"payload"


@pytest.mark.parametrize(
    "url",
    [
        "http://allowed.example/file.bin",
        "https://other.example/file.bin",
        "https://user:secret@allowed.example/file.bin",
        "https://allowed.example:8443/file.bin",
        "https://allowed.example/file.bin#fragment",
    ],
)
def test_download_refuses_a_url_outside_the_allowed_hosts_before_connecting(
    tmp_path, monkeypatch, url
):
    def refuse_to_connect(*_):
        raise AssertionError("must not connect")

    monkeypatch.setattr(urllib.request, "build_opener", refuse_to_connect)
    destination = tmp_path / "file.bin"

    with pytest.raises(ValueError, match="host refused"):
        bounded_download.download(
            url, destination, hosts=HOSTS, max_bytes=100, timeout=5,
            refusal="host refused", too_large="payload too large",
        )
    assert not destination.exists()


def test_download_stops_at_the_cap_and_leaves_nothing_behind(tmp_path, monkeypatch):
    _serve(monkeypatch, b"x" * 101)
    destination = tmp_path / "file.bin"

    with pytest.raises(RuntimeError, match="payload too large"):
        _download(destination)
    assert not destination.exists()


def test_an_exclusive_download_refuses_a_file_already_at_the_destination(tmp_path, monkeypatch):
    _serve(monkeypatch, b"payload")
    destination = tmp_path / "file.bin"
    destination.write_bytes(b"planted")

    with pytest.raises(FileExistsError):
        _download(destination, exclusive=True)
    assert _download(destination) == (7, hashlib.sha256(b"payload").hexdigest())


def test_download_accepts_exactly_the_cap(tmp_path, monkeypatch):
    _serve(monkeypatch, b"x" * 100)

    assert _download(tmp_path / "file.bin")[0] == 100


def test_download_without_redirects_installs_the_refusing_handler(tmp_path, monkeypatch):
    handlers = _serve(monkeypatch, b"payload")
    _download(tmp_path / "file.bin")

    assert handlers == [bounded_download.NoRedirectHandler]


def test_download_that_follows_redirects_refuses_a_final_url_on_another_host(
    tmp_path, monkeypatch
):
    _serve(monkeypatch, b"payload", url="https://other.example/file.bin")
    destination = tmp_path / "file.bin"

    with pytest.raises(ValueError, match="host refused"):
        _download(destination, follow_redirects=True)
    assert not destination.exists()


def test_the_redirect_handler_follows_only_allowed_hosts():
    handler = bounded_download.allowed_host_redirects(HOSTS, "host refused")()
    request = urllib.request.Request(URL)

    with pytest.raises(ValueError, match="host refused"):
        handler.redirect_request(
            request, io.BytesIO(), 302, "Found", http.client.HTTPMessage(), "https://evil.example/x"
        )
    followed = handler.redirect_request(
        request, io.BytesIO(), 302, "Found", http.client.HTTPMessage(), "https://allowed.example/other.bin"
    )
    assert followed is not None and followed.full_url == "https://allowed.example/other.bin"


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(URL, code, f"HTTP {code}", http.client.HTTPMessage(), None)


class _FlakyResponse:
    def __init__(self, first_chunk: bytes, exc: BaseException) -> None:
        self._chunks = [first_chunk]
        self._exc = exc

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def geturl(self) -> str:
        return URL

    def read(self, _size: int = -1) -> bytes:
        if self._chunks:
            return self._chunks.pop(0)
        raise self._exc


def _serve_sequence(monkeypatch, outcomes: list[object]) -> tuple[list[int], list[float]]:
    attempts: list[int] = []
    sleeps: list[float] = []

    class Opener:
        def open(self, request, timeout):
            index = len(attempts)
            attempts.append(index + 1)
            outcome = outcomes[index]
            if isinstance(outcome, BaseException):
                raise outcome
            if isinstance(outcome, bytes):
                return _Response(outcome)
            return outcome

    monkeypatch.setattr(urllib.request, "build_opener", lambda *_: Opener())
    monkeypatch.setattr(time, "sleep", sleeps.append)
    return attempts, sleeps


@pytest.mark.parametrize("code", [502, 503, 504])
def test_download_retries_transient_http_errors_with_exponential_backoff(tmp_path, monkeypatch, code):
    attempts, sleeps = _serve_sequence(monkeypatch, [_http_error(code), _http_error(code), b"ok"])
    destination = tmp_path / "file.bin"

    result = _download(destination, exclusive=True, retry_backoff_seconds=0.5)

    assert result == (2, hashlib.sha256(b"ok").hexdigest())
    assert destination.read_bytes() == b"ok"
    assert attempts == [1, 2, 3]
    assert sleeps == [0.5, 1.0]


def test_download_exhausts_retry_attempts_and_leaves_nothing_behind(tmp_path, monkeypatch):
    attempts, sleeps = _serve_sequence(
        monkeypatch, [_http_error(503), _http_error(503), _http_error(503)]
    )
    destination = tmp_path / "file.bin"

    with pytest.raises(urllib.error.HTTPError) as exc_info:
        _download(destination, exclusive=True, max_attempts=3, retry_backoff_seconds=1.0)

    assert exc_info.value.code == 503
    assert attempts == [1, 2, 3]
    assert sleeps == [1.0, 2.0]
    assert not destination.exists()


@pytest.mark.parametrize(
    "error",
    [
        ConnectionResetError("reset"),
        http.client.IncompleteRead(b"part", 10),
        TimeoutError("timed out"),
        urllib.error.URLError(ConnectionResetError("reset")),
        urllib.error.URLError(TimeoutError("timed out")),
        urllib.error.URLError(OSError("network unreachable")),
    ],
)
def test_download_retries_transient_transport_errors(tmp_path, monkeypatch, error):
    attempts, sleeps = _serve_sequence(monkeypatch, [error, b"recovered"])
    destination = tmp_path / "file.bin"

    assert _download(destination, exclusive=True, retry_backoff_seconds=0.25) == (
        9, hashlib.sha256(b"recovered").hexdigest()
    )
    assert attempts == [1, 2]
    assert sleeps == [0.25]


def test_download_unlinks_partial_file_before_retrying_exclusive(tmp_path, monkeypatch):
    flaky = _FlakyResponse(b"partial", http.client.IncompleteRead(b"partial", 20))
    attempts, sleeps = _serve_sequence(monkeypatch, [flaky, b"complete"])
    destination = tmp_path / "file.bin"

    assert _download(destination, exclusive=True, retry_backoff_seconds=0.1) == (
        8, hashlib.sha256(b"complete").hexdigest()
    )
    assert destination.read_bytes() == b"complete"
    assert attempts == [1, 2]
    assert sleeps == [0.1]


def test_download_unlinks_partial_file_after_final_retry_failure(tmp_path, monkeypatch):
    flaky1 = _FlakyResponse(b"partial1", ConnectionResetError("reset"))
    flaky2 = _FlakyResponse(b"partial2", ConnectionResetError("reset"))
    attempts, sleeps = _serve_sequence(monkeypatch, [flaky1, flaky2])
    destination = tmp_path / "file.bin"

    with pytest.raises(ConnectionResetError):
        _download(destination, exclusive=True, max_attempts=2, retry_backoff_seconds=0.1)

    assert attempts == [1, 2]
    assert sleeps == [0.1]
    assert not destination.exists()


@pytest.mark.parametrize(
    "error",
    [
        _http_error(400),
        _http_error(401),
        _http_error(403),
        _http_error(404),
        _http_error(500),
        ssl.SSLError("certificate verify failed"),
        urllib.error.URLError(ssl.SSLError("certificate verify failed")),
        ValueError("host refused"),
        RuntimeError("payload too large"),
        FileExistsError("exists"),
    ],
)
def test_download_does_not_retry_non_retryable_errors(tmp_path, monkeypatch, error):
    attempts, sleeps = _serve_sequence(monkeypatch, [error, b"should not run"])
    destination = tmp_path / "file.bin"

    with pytest.raises(type(error)):
        _download(destination, exclusive=True)

    assert attempts == [1]
    assert sleeps == []
    assert not destination.exists()


def test_download_exclusive_refusal_keeps_existing_file(tmp_path, monkeypatch):
    attempts, sleeps = _serve_sequence(monkeypatch, [b"payload"])
    destination = tmp_path / "file.bin"
    destination.write_bytes(b"planted")

    with pytest.raises(FileExistsError):
        _download(destination, exclusive=True)

    assert destination.read_bytes() == b"planted"
    assert attempts == [1]
    assert sleeps == []


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_attempts": 0}, "max_attempts"),
        ({"retry_backoff_seconds": -0.1}, "retry_backoff_seconds"),
    ],
)
def test_download_validates_retry_arguments(tmp_path, monkeypatch, kwargs, message):
    monkeypatch.setattr(urllib.request, "build_opener", lambda *_: (_ for _ in ()).throw(AssertionError("must not connect")))
    with pytest.raises(ValueError, match=message):
        _download(tmp_path / "file.bin", **kwargs)
