"""Unit tests for the lightweight GitHub release update checker."""

from __future__ import annotations

import http.client
import io
import json
from unittest.mock import patch

from mic_eq import update_check


class _FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def test_parse_version_handles_tags_and_invalid_inputs():
    assert update_check.parse_version("v1.25.0") == (1, 25, 0)
    assert update_check.parse_version("1.26.3-rc.1") == (1, 26, 3)
    assert update_check.parse_version("1.26.3rc1") == (1, 26, 3)
    assert update_check.parse_version("1.26.3-rc1") == (1, 26, 3)
    assert update_check.parse_version("not-a-version") is None
    assert update_check.parse_version("") is None


def test_is_newer_version():
    assert update_check.is_newer_version("v1.26.0", "1.25.0") is True
    assert update_check.is_newer_version("v1.25.1", "1.25.0") is True
    assert update_check.is_newer_version("v1.26.0", "1.26.0-rc.1") is True
    assert update_check.is_newer_version("v1.26.0", "1.26.0rc1") is True
    assert update_check.is_newer_version("v1.26.0-rc.10", "1.26.0-rc.9") is True
    assert update_check.is_newer_version("v1.26.0-rc.10", "1.26.0rc9") is True
    assert update_check.is_newer_version("v1.26.0-rc.9", "1.26.0-rc.10") is False
    assert update_check.is_newer_version("v1.26.0-rc.1", "1.26.0rc1") is False
    assert update_check.is_newer_version("v1.26.0-rc1", "1.26.0") is False
    assert update_check.is_newer_version("v1.25.0", "1.25.0") is False
    assert update_check.is_newer_version("v1.24.9", "1.25.0") is False
    assert update_check.is_newer_version("bad", "1.25.0") is False


def test_fetch_latest_release_parses_valid_github_payload():
    payload = {
        "tag_name": "v1.26.0",
        "html_url": "https://github.com/FueledByRedBull/audio-forge/releases/tag/v1.26.0",
        "draft": False,
        "prerelease": False,
    }
    raw = json.dumps(payload).encode("utf-8")
    with patch("mic_eq.update_check._http_get_bytes", return_value=raw):
        info = update_check.fetch_latest_release(current_version="1.25.0")
    assert info == update_check.ReleaseInfo(
        tag="v1.26.0",
        version=(1, 26, 0),
        url="https://github.com/FueledByRedBull/audio-forge/releases/tag/v1.26.0",
    )


def test_fetch_latest_release_ignores_prerelease_and_sanitizes_url():
    prerelease = json.dumps({"tag_name": "v1.26.0", "prerelease": True}).encode("utf-8")
    with patch("mic_eq.update_check._http_get_bytes", return_value=prerelease):
        assert update_check.fetch_latest_release(current_version="1.25.0") is None

    odd_url = json.dumps({"tag_name": "v1.26.0", "html_url": "http://example.com/evil"}).encode("utf-8")
    with patch("mic_eq.update_check._http_get_bytes", return_value=odd_url):
        info = update_check.fetch_latest_release(current_version="1.25.0")
    assert info is not None
    assert info.url == update_check.RELEASES_PAGE_URL


def test_check_for_update_distinguishes_up_to_date_and_network_errors():
    current_payload = json.dumps({"tag_name": "v1.25.0"}).encode("utf-8")
    with patch("mic_eq.update_check._http_get_bytes", return_value=current_payload):
        result = update_check.check_for_update(current_version="1.25.0")
    assert result.status == "up_to_date"

    with patch("mic_eq.update_check._http_get_bytes", side_effect=http.client.IncompleteRead(b"")):
        error_result = update_check.check_for_update(current_version="1.25.0")
    assert error_result.status == "error"
    assert error_result.release is None

    with patch("mic_eq.update_check._http_get_bytes", side_effect=OSError("offline")):
        assert update_check.fetch_latest_release(current_version="1.25.0") is None

    bad_local = update_check.check_for_update(current_version="not-a-version")
    assert bad_local.status == "error"
    assert bad_local.release is None

    with patch("mic_eq.update_check._http_get_bytes", return_value=current_payload):
        rc_upgrade = update_check.check_for_update(current_version="1.25.0rc1")
    assert rc_upgrade.status == "update"
    assert rc_upgrade.release is not None
    assert rc_upgrade.release.tag == "v1.25.0"


def test_auto_check_is_disabled_under_pytest():
    assert update_check.should_auto_check() is False


def test_fetch_latest_release_returns_none_when_up_to_date_and_pins_repo_url():
    current_payload = json.dumps({"tag_name": "v1.25.0"}).encode("utf-8")
    with patch("mic_eq.update_check._http_get_bytes", return_value=current_payload):
        assert update_check.fetch_latest_release(current_version="1.25.0") is None

    other_repo = json.dumps(
        {"tag_name": "v1.26.0", "html_url": "https://github.com/other-org/fake/releases/tag/v1.26.0"}
    ).encode("utf-8")
    with patch("mic_eq.update_check._http_get_bytes", return_value=other_repo):
        info = update_check.fetch_latest_release(current_version="1.25.0")
    assert info is not None
    assert info.url == update_check.RELEASES_PAGE_URL


def test_should_check_now_enforces_24_hour_throttle():
    from datetime import datetime, timezone

    now = datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc)
    assert update_check.should_check_now("", now=now) is True
    assert update_check.should_check_now("not-a-timestamp", now=now) is True
    assert update_check.should_check_now("2026-12-07T11:00:00+00:00", now=now) is False
    assert update_check.should_check_now("2026-12-06T11:59:59+00:00", now=now) is True


def test_main_window_emit_update_check_result_handles_dead_or_deleted_window():
    import weakref
    from mic_eq.ui.main_window import MainWindow

    class _DeletedSignal:
        def emit(self, *_args):
            raise RuntimeError("Internal C++ object already deleted")

    class _Window:
        def __init__(self, quitting: bool = False):
            self._quitting = quitting
            self._update_check_ready = _DeletedSignal()

    w = _Window()
    ref = weakref.ref(w)
    MainWindow._emit_update_check_result(ref, object(), False)  # must not raise
    del w
    MainWindow._emit_update_check_result(ref, object(), False)  # dead ref must not raise


def test_check_for_update_async_delivers_up_to_date_so_background_throttle_persists(monkeypatch):
    import threading

    delivered: list[update_check.UpdateCheckResult] = []
    done = threading.Event()
    monkeypatch.setattr(update_check, "should_auto_check", lambda: True)
    monkeypatch.setattr(
        update_check,
        "check_for_update",
        lambda **_kwargs: update_check.UpdateCheckResult(status="up_to_date"),
    )

    def _on_result(res: update_check.UpdateCheckResult) -> None:
        delivered.append(res)
        done.set()

    update_check.check_for_update_async("1.25.0", _on_result, force=False)
    assert done.wait(timeout=3.0)
    assert [r.status for r in delivered] == ["up_to_date"]


def test_main_window_update_controller_throttle_unminimize_and_opt_out(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from mic_eq.config import AppConfig
    from mic_eq.ui import main_window
    from mic_eq.ui.main_window import MainWindow

    saved_configs: list[AppConfig] = []
    monkeypatch.setattr(main_window, "save_config", lambda cfg: saved_configs.append(cfg))

    class _FakeWindow:
        def __init__(self) -> None:
            self._quitting = False
            self._update_check_in_flight = True
            self._update_check_retry_after = 0.0
            self._pending_update_release: update_check.ReleaseInfo | None = None
            self.config = AppConfig()
            self.status_message = SimpleNamespace(messages=[], showMessage=lambda msg, ms=0: self.status_message.messages.append((msg, ms)))
            self._tray_icon = SimpleNamespace(isVisible=lambda: True, showMessage=Mock())
            self._visible = True
            self._minimized = True
            self._sync_meter_timer = Mock()
            self._save_preference = Mock()

        def isVisible(self) -> bool:
            return self._visible

        def isMinimized(self) -> bool:
            return self._minimized

        _replay_pending_update_notice = MainWindow._replay_pending_update_notice
        _on_window_state_changed = MainWindow._on_window_state_changed
        _on_auto_update_checks_toggled = MainWindow._on_auto_update_checks_toggled
        _on_update_check_result = MainWindow._on_update_check_result

    w = _FakeWindow()
    # 1) Background up_to_date persists last_update_check_utc so 24h throttle engages.
    w._on_update_check_result(update_check.UpdateCheckResult(status="up_to_date"), False)
    assert w._update_check_in_flight is False
    assert w.config.last_update_check_utc != ""
    assert len(saved_configs) == 1

    # 2) Background update received while minimized is saved and replayed on taskbar un-minimize.
    release = update_check.ReleaseInfo(
        tag="v1.26.0",
        version=(1, 26, 0),
        url=update_check.RELEASES_PAGE_URL,
    )
    w._on_update_check_result(update_check.UpdateCheckResult(status="update", release=release), False)
    assert w._pending_update_release == release
    assert w._tray_icon.showMessage.call_count == 1
    w._minimized = False
    w._on_window_state_changed()
    assert w._pending_update_release is None
    assert any("v1.26.0" in msg for msg, _ in w.status_message.messages)

    # 3) Opting out clears any pending notice, saves via _save_preference, and drops late results.
    w._minimized = True
    w._pending_update_release = release
    w._on_auto_update_checks_toggled(False)
    assert w.config.check_for_updates_enabled is False
    assert w._pending_update_release is None
    assert w._save_preference.call_count == 1
    prior_messages = len(w.status_message.messages)
    w._on_update_check_result(update_check.UpdateCheckResult(status="update", release=release), False)
    assert w._pending_update_release is None
    assert len(w.status_message.messages) == prior_messages

    # 4) Background error arms bounded retry backoff without persisting last_update_check_utc.
    w.config.check_for_updates_enabled = True
    prev_stamp = w.config.last_update_check_utc
    w._on_update_check_result(update_check.UpdateCheckResult(status="error", error="timeout"), False)
    assert w.config.last_update_check_utc == prev_stamp
    assert w._update_check_retry_after > 0.0


def test_parse_version_rejects_malformed_unhyphenated_suffix():
    assert update_check.parse_version("v1.25.01") is None
    assert update_check.parse_version("1.25.0-beta.1") == (1, 25, 0)


def test_suppressed_background_check_does_not_wedge_manual_update_check(monkeypatch):
    from types import SimpleNamespace
    from mic_eq.config import AppConfig
    from mic_eq.ui.main_window import MainWindow

    monkeypatch.setenv("AUDIOFORGE_DISABLE_UPDATE_CHECK", "1")
    launched: list[bool] = []
    monkeypatch.setattr(
        update_check,
        "check_for_update",
        lambda **_kwargs: update_check.UpdateCheckResult(status="up_to_date"),
    )

    class _FakeWindow:
        def __init__(self) -> None:
            self._quitting = False
            self._update_check_in_flight = False
            self._update_check_retry_after = 0.0
            self.config = AppConfig()
            self.status_message = SimpleNamespace(
                messages=[],
                showMessage=lambda msg, ms=0: self.status_message.messages.append((msg, ms)),
            )
            self._update_check_ready = SimpleNamespace(emit=lambda info, interactive: launched.append(interactive))

        _start_background_update_check = MainWindow._start_background_update_check
        _check_for_updates_interactive = MainWindow._check_for_updates_interactive
        _emit_update_check_result = staticmethod(MainWindow._emit_update_check_result)

    w = _FakeWindow()
    # Background check is suppressed by AUDIOFORGE_DISABLE_UPDATE_CHECK=1 and must NOT stick in-flight.
    w._start_background_update_check()
    assert w._update_check_in_flight is False

    # Manual Check for Updates must still start cleanly instead of reporting "Already checking".
    w._check_for_updates_interactive()
    assert not any("Already checking" in msg for msg, _ in w.status_message.messages)
    assert any("Checking GitHub" in msg for msg, _ in w.status_message.messages)


def test_urllib_get_bytes_reads_bounded_response():
    raw = b'{"tag_name":"v1.26.0"}'
    with patch("urllib.request.urlopen", return_value=_FakeResponse(raw)):
        got = update_check._urllib_get_bytes(
            "https://api.github.com/repos/FueledByRedBull/audio-forge/releases/latest",
            headers={"Accept": "application/vnd.github+json", "User-Agent": "AudioForge/1.25.0"},
            timeout=2.0,
            max_bytes=12,
        )
    assert got == raw[:12]


def test_winhttp_get_bytes_streams_chunks_enforces_status_limits_and_closes_handles():
    import ctypes
    import pytest

    class _FakeWinHttp:
        def __init__(self, *, status: int = 200, chunks: list[bytes] | None = None, fail_send: bool = False):
            self.status = status
            self.chunks = list(chunks if chunks is not None else [b'{"tag_name":', b'"v1.26.0"}'])
            self.fail_send = fail_send
            self.closed: list[int] = []
            self.seen_agent: str | None = None
            self.seen_connect: tuple[str, int] | None = None
            self.seen_request: tuple[str, str, int] | None = None
            self.seen_headers: str | None = None
            self.seen_options: list[tuple[int, int]] = []

        def WinHttpOpen(self, agent, access_type, _proxy, _bypass, _flags):
            self.seen_agent = agent
            assert access_type == update_check._WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY
            return 101

        def WinHttpSetTimeouts(self, h_session, r, c, s, recv):
            assert h_session == 101
            assert r == c == s == recv == 3500
            return 1

        def WinHttpConnect(self, h_session, host, port, _reserved):
            assert h_session == 101
            self.seen_connect = (host, port)
            return 202

        def WinHttpOpenRequest(self, h_connect, verb, obj, _ver, _ref, _accept, flags):
            assert h_connect == 202
            self.seen_request = (verb, obj, flags)
            return 303

        def WinHttpSetOption(self, h_request, option, buf_ptr, size):
            assert h_request == 303
            val = ctypes.c_uint32.from_address(ctypes.addressof(buf_ptr._obj)).value
            self.seen_options.append((option, val))
            assert size == ctypes.sizeof(ctypes.c_uint32)
            return 1

        def WinHttpAddRequestHeaders(self, h_request, hdrs, length, _modifiers):
            assert h_request == 303
            assert length == len(hdrs)
            self.seen_headers = hdrs
            return 1

        def WinHttpSendRequest(self, h_request, *_args):
            assert h_request == 303
            return 0 if self.fail_send else 1

        def WinHttpReceiveResponse(self, h_request, _reserved):
            assert h_request == 303
            return 1

        def WinHttpQueryHeaders(self, h_request, _level, _name, buf_ptr, _len_ptr, _idx):
            assert h_request == 303
            buf_ptr._obj.value = self.status
            return 1

        def WinHttpQueryDataAvailable(self, h_request, avail_ptr):
            assert h_request == 303
            avail_ptr._obj.value = len(self.chunks[0]) if self.chunks else 0
            return 1

        def WinHttpReadData(self, h_request, buf, to_read, read_ptr):
            assert h_request == 303
            chunk = self.chunks[0]
            take = chunk[:to_read]
            if len(take) < len(chunk):
                self.chunks[0] = chunk[to_read:]
            else:
                self.chunks.pop(0)
            ctypes.memmove(buf, take, len(take))
            read_ptr._obj.value = len(take)
            return 1

        def WinHttpCloseHandle(self, handle):
            self.closed.append(handle)
            return 1

    fake = _FakeWinHttp()
    data = update_check._winhttp_get_bytes(
        "https://api.github.com/repos/FueledByRedBull/audio-forge/releases/latest?per_page=1",
        headers={"Accept": "application/vnd.github+json", "User-Agent": "AudioForge/1.25.0"},
        timeout=3.5,
        max_bytes=1024,
        dll=fake,
    )
    assert data == b'{"tag_name":"v1.26.0"}'
    assert fake.seen_agent == "AudioForge/1.25.0"
    assert fake.seen_connect == ("api.github.com", 443)
    assert fake.seen_request == (
        "GET",
        "/repos/FueledByRedBull/audio-forge/releases/latest?per_page=1",
        update_check._WINHTTP_FLAG_SECURE,
    )
    assert fake.seen_headers == "Accept: application/vnd.github+json"
    assert (
        update_check._WINHTTP_OPTION_REDIRECT_POLICY,
        update_check._WINHTTP_OPTION_REDIRECT_POLICY_DISALLOW_HTTPS_TO_HTTP,
    ) in fake.seen_options
    assert fake.closed == [303, 202, 101]

    # Respects max_bytes cap across chunks.
    capped = _FakeWinHttp(chunks=[b"abcdef", b"ghijkl"])
    assert (
        update_check._winhttp_get_bytes(
            "https://api.github.com/test",
            headers={},
            timeout=3.5,
            max_bytes=8,
            dll=capped,
        )
        == b"abcdefgh"
    )
    assert capped.closed == [303, 202, 101]

    # Non-2xx status raises OSError and still closes all handles.
    not_found = _FakeWinHttp(status=404)
    with pytest.raises(OSError, match="HTTP 404"):
        update_check._winhttp_get_bytes(
            "https://api.github.com/missing",
            headers={},
            timeout=3.5,
            max_bytes=1024,
            dll=not_found,
        )
    assert not_found.closed == [303, 202, 101]

    # Send failure still closes all handles cleanly.
    failed = _FakeWinHttp(fail_send=True)
    with pytest.raises(OSError):
        update_check._winhttp_get_bytes(
            "https://api.github.com/fail",
            headers={},
            timeout=3.5,
            max_bytes=1024,
            dll=failed,
        )
    assert failed.closed == [303, 202, 101]

    # Rejects non-HTTP(S) schemes, bad headers, and invalid timeouts before touching DLL.
    with pytest.raises(ValueError, match="Unsupported URL scheme"):
        update_check._winhttp_get_bytes("file:///C:/Windows/win.ini", headers={}, timeout=1.0, max_bytes=64, dll=fake)
    with pytest.raises(ValueError, match="Invalid HTTP header"):
        update_check._winhttp_get_bytes("https://api.github.com/x", headers={"X-Bad": "a\r\nb"}, timeout=1.0, max_bytes=64, dll=fake)
    with pytest.raises(ValueError, match="Invalid timeout"):
        update_check._winhttp_get_bytes("https://api.github.com/x", headers={}, timeout=0.0, max_bytes=64, dll=fake)


def test_winhttp_honors_process_proxy_env_and_formats_step_errors(monkeypatch):
    monkeypatch.setenv("https_proxy", "http://127.0.0.1:8888")
    monkeypatch.delenv("no_proxy", raising=False)
    assert update_check._resolve_winhttp_proxy("https", "api.github.com") == "127.0.0.1:8888"

    monkeypatch.setenv("no_proxy", "api.github.com")
    assert update_check._resolve_winhttp_proxy("https", "api.github.com") is None

    monkeypatch.delenv("no_proxy", raising=False)
    seen: list[tuple[int, str | None]] = []

    class _ProxyWinHttp:
        def WinHttpOpen(self, _agent, access_type, proxy, _bypass, _flags):
            seen.append((access_type, proxy))
            return 0

    try:
        update_check._winhttp_get_bytes(
            "https://api.github.com/repos/FueledByRedBull/audio-forge/releases/latest",
            headers={},
            timeout=2.0,
            max_bytes=64,
            dll=_ProxyWinHttp(),
        )
    except OSError as exc:
        assert "WinHttpOpen failed (WinHTTP error" in str(exc)
    else:
        raise AssertionError("Expected WinHttpOpen failure")
    assert seen == [(update_check._WINHTTP_ACCESS_TYPE_NAMED_PROXY, "127.0.0.1:8888")]
