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


def test_check_for_update_parses_valid_github_payload():
    payload = {
        "tag_name": "v1.26.0",
        "html_url": "https://github.com/FueledByRedBull/audio-forge/releases/tag/v1.26.0",
        "draft": False,
        "prerelease": False,
    }
    raw = json.dumps(payload).encode("utf-8")
    with patch("mic_eq.update_check._http_get_bytes", return_value=raw):
        result = update_check.check_for_update(current_version="1.25.0")
    assert result.status == "update"
    assert result.release == update_check.ReleaseInfo(
        tag="v1.26.0",
        version=(1, 26, 0),
        url="https://github.com/FueledByRedBull/audio-forge/releases/tag/v1.26.0",
    )


def test_check_for_update_ignores_prerelease_and_sanitizes_url():
    prerelease = json.dumps({"tag_name": "v1.26.0", "prerelease": True}).encode("utf-8")
    with patch("mic_eq.update_check._http_get_bytes", return_value=prerelease):
        prerelease_result = update_check.check_for_update(current_version="1.25.0")
    assert prerelease_result.status == "up_to_date"
    assert prerelease_result.release is None

    odd_url = json.dumps({"tag_name": "v1.26.0", "html_url": "http://example.com/evil"}).encode("utf-8")
    with patch("mic_eq.update_check._http_get_bytes", return_value=odd_url):
        result = update_check.check_for_update(current_version="1.25.0")
    assert result.status == "update"
    assert result.release is not None
    assert result.release.url == update_check.RELEASES_PAGE_URL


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
        offline = update_check.check_for_update(current_version="1.25.0")
    assert offline.status == "error"
    assert offline.release is None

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


def test_check_for_update_reports_no_update_when_current_and_pins_repo_url():
    current_payload = json.dumps({"tag_name": "v1.25.0"}).encode("utf-8")
    with patch("mic_eq.update_check._http_get_bytes", return_value=current_payload):
        assert update_check.check_for_update(current_version="1.25.0").status == "up_to_date"

    other_repo = json.dumps(
        {"tag_name": "v1.26.0", "html_url": "https://github.com/other-org/fake/releases/tag/v1.26.0"}
    ).encode("utf-8")
    with patch("mic_eq.update_check._http_get_bytes", return_value=other_repo):
        result = update_check.check_for_update(current_version="1.25.0")
    assert result.status == "update"
    assert result.release is not None
    assert result.release.url == update_check.RELEASES_PAGE_URL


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

    def _save_ok(cfg: AppConfig) -> bool:
        saved_configs.append(cfg)
        return True

    monkeypatch.setattr(main_window, "save_config", _save_ok)

    class _FakeWindow:
        def __init__(self) -> None:
            self._quitting = False
            self._update_check_in_flight = True
            self._update_check_retry_after = 0.0
            self._pending_update_release: update_check.ReleaseInfo | None = None
            self.config = AppConfig()
            self.problems: list[tuple[str, str | None]] = []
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
        _save_config_safely = MainWindow._save_config_safely

        def _set_problem(self, key: str, message: str | None) -> None:
            self.problems.append((key, message))

    w = _FakeWindow()
    # 1) Background up_to_date persists last_update_check_utc so 24h throttle engages.
    w._on_update_check_result(update_check.UpdateCheckResult(status="up_to_date"), False)
    assert w._update_check_in_flight is False
    assert w.config.last_update_check_utc != ""
    assert len(saved_configs) == 1
    assert w.problems == [("save", None)]

    # A failed timestamp save raises the same banner as every other save.
    w.problems.clear()
    monkeypatch.setattr(main_window, "save_config", lambda cfg: False)
    w._on_update_check_result(update_check.UpdateCheckResult(status="up_to_date"), False)
    assert w.problems == [("save", main_window.SAVE_PROBLEM)]
    monkeypatch.setattr(main_window, "save_config", _save_ok)
    w.problems.clear()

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


def _serve(routes: dict[str, tuple[int, bytes]]):
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    seen_headers: list[dict[str, str]] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen_headers.append(dict(self.headers.items()))
            status, body = routes.get(self.path, (404, b"missing"))
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}", seen_headers


def _qt_get_on_worker(url: str, *, max_bytes: int = 1024, headers: dict[str, str] | None = None):
    import threading

    outcome: list[object] = []

    def _work() -> None:
        try:
            outcome.append(
                update_check._qt_get_bytes(url, headers=headers or {}, timeout=5.0, max_bytes=max_bytes)
            )
        except Exception as exc:
            outcome.append(exc)

    # The production check runs on a worker thread with its own event loop.
    worker = threading.Thread(target=_work)
    worker.start()
    worker.join(timeout=15.0)
    assert outcome, "Qt request did not finish"
    return outcome[0]


def test_qt_get_bytes_reads_body_sends_headers_and_reports_http_errors(qapp):
    body = b'{"tag_name":"v1.26.0"}'
    server, base, seen_headers = _serve({"/latest": (200, body), "/big": (200, b"x" * 4096)})
    try:
        got = _qt_get_on_worker(
            f"{base}/latest",
            headers={"Accept": "application/vnd.github+json", "User-Agent": "AudioForge/1.25.0"},
        )
        assert got == body
        assert seen_headers[0]["Accept"] == "application/vnd.github+json"
        assert seen_headers[0]["User-Agent"] == "AudioForge/1.25.0"

        missing = _qt_get_on_worker(f"{base}/nope")
        assert isinstance(missing, OSError)

        oversized = _qt_get_on_worker(f"{base}/big", max_bytes=1024)
        assert isinstance(oversized, OSError)
        assert "larger than 1024 bytes" in str(oversized)
    finally:
        server.shutdown()
        server.server_close()


def test_qt_get_bytes_rejects_non_ascii_header_values(qapp):
    import pytest

    with pytest.raises(UnicodeEncodeError):
        update_check._qt_get_bytes(
            "http://127.0.0.1:9/", headers={"User-Agent": "AudioForge/é"}, timeout=1.0, max_bytes=64
        )


def test_http_get_bytes_uses_qt_on_windows_and_urllib_elsewhere(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(update_check, "_qt_get_bytes", lambda *_a, **_k: calls.append("qt") or b"")
    monkeypatch.setattr(update_check, "_urllib_get_bytes", lambda *_a, **_k: calls.append("urllib") or b"")
    for platform in ("win32", "linux"):
        monkeypatch.setattr(update_check.sys, "platform", platform)
        update_check._http_get_bytes("https://api.github.com/x", headers={}, timeout=1.0, max_bytes=8)
    assert calls == ["qt", "urllib"]


