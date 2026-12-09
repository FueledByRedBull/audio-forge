"""Contracts for sanitized repository screenshot generation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from PySide6.QtCore import QObject
from PySide6.QtQuick import QQuickWindow

from mic_eq.config_parts import app_config, presets
from mic_eq.ui import main_window
from mic_eq.ui.main_window_parts import presets as window_presets
from mic_eq.ui.shell_state import ChoiceState
from tools.capture_repository_screenshots import (
    SANITIZED_INPUT_DEVICES,
    SANITIZED_OUTPUT_DEVICES,
    SCREENSHOTS,
    _install_sanitized_sources,
    _select_data,
    _write_optimized_png,
    capture_screenshots,
)


def test_capture_never_reports_the_users_presets_refused_for_age() -> None:
    old = presets.get_presets_dir() / "old.json"
    old.parent.mkdir(parents=True, exist_ok=True)
    old.write_text(json.dumps({"name": "Old Warm", "version": "1.11.0"}), encoding="utf-8")
    assert window_presets.find_presets_refused_for_age()

    with _install_sanitized_sources():
        assert window_presets.find_presets_refused_for_age() == []


def test_the_test_window_never_reports_presets_refused_for_age(isolated_main_window) -> None:
    old = presets.get_presets_dir() / "old.json"
    old.parent.mkdir(parents=True, exist_ok=True)
    old.write_text(json.dumps({"name": "Old Warm", "version": "1.11.0"}), encoding="utf-8")

    assert window_presets.find_presets_refused_for_age() == []


def test_screenshot_selection_rejects_stale_identifiers(qapp):
    host = QObject()
    combo = ChoiceState(host)
    combo.addItem("RNNoise", "rnnoise")
    _select_data(combo, "rnnoise")
    assert combo.currentData() == "rnnoise"
    with pytest.raises(ValueError, match="unavailable"):
        _select_data(combo, "deepfilter_ll")


def test_screenshot_manifest_covers_required_views_and_alt_text() -> None:
    views = {item["view"] for item in SCREENSHOTS}
    assert views == {"routing_eq", "overview", "voice_setup"}
    assert len({item["filename"] for item in SCREENSHOTS}) == len(SCREENSHOTS)
    assert all(item["filename"].endswith(".png") for item in SCREENSHOTS)
    assert all(len(item["alt"].split()) >= 8 for item in SCREENSHOTS)
    readme = (Path(__file__).resolve().parents[2] / "README.md").read_text(
        encoding="utf-8"
    )
    for item in SCREENSHOTS:
        expected = f"![{item['alt']}](docs/images/{item['filename']})"
        assert expected in readme


def test_sanitized_capture_devices_are_explicit_and_non_local() -> None:
    names = [
        device.name
        for device in (*SANITIZED_INPUT_DEVICES, *SANITIZED_OUTPUT_DEVICES)
    ]
    assert names
    assert len(names) == len(set(names))
    assert all("ancha" not in name.lower() for name in names)
    assert any("Virtual Route" in name for name in names)


# The capture tool renders in the Windows UI font so the README images stay stable: skipped off
# Windows, where a runner without the font must fail rather than skip.
@pytest.mark.skipif(sys.platform != "win32", reason="Rendered in the Windows UI font")
def test_capture_generates_nonempty_portable_pngs_and_report(
    tmp_path: Path,
) -> None:
    original_sources = {
        name: getattr(module, name)
        for module, name in (
            (main_window, "load_config"),
            (main_window, "save_config"),
            (window_presets, "list_presets"),
            (window_presets, "find_presets_refused_for_age"),
            (main_window, "list_input_devices"),
            (main_window, "list_output_devices"),
        )
    }
    output_dir = tmp_path / "images"
    report_path = tmp_path / "report.json"
    report = capture_screenshots(output_dir, report_path)

    assert main_window.load_config is original_sources["load_config"]
    assert main_window.save_config is original_sources["save_config"]
    assert window_presets.list_presets is original_sources["list_presets"]
    assert (
        window_presets.find_presets_refused_for_age
        is original_sources["find_presets_refused_for_age"]
    )
    assert main_window.list_input_devices is original_sources["list_input_devices"]
    assert main_window.list_output_devices is original_sources["list_output_devices"]
    assert main_window.load_config is app_config.load_config
    assert main_window.save_config is app_config.save_config

    assert all(report["checks"].values())
    assert report["capture_contract"]["reads_user_config"] is False
    assert report["capture_contract"]["enumerates_real_devices"] is False
    assert len(report["screenshots"]) == 3
    for item in report["screenshots"]:
        path = output_dir / item["filename"]
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert item["bytes"] == path.stat().st_size
        assert item["width"] > 600
        assert item["height"] > 500

    loaded = json.loads(report_path.read_text(encoding="utf-8"))
    serialized = json.dumps(loaded)
    assert str(tmp_path) not in serialized


def test_png_writer_failure_is_not_silent(monkeypatch, qapp, tmp_path: Path) -> None:
    class FailingWriter:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def setCompression(self, _value: int) -> None:
            pass

        def setOptimizedWrite(self, _value: bool) -> None:
            pass

        def write(self, _image) -> bool:
            return False

        def errorString(self) -> str:
            return "synthetic failure"

    monkeypatch.setattr(
        "tools.capture_repository_screenshots.QImageWriter",
        FailingWriter,
    )
    window = QQuickWindow()
    window.resize(100, 100)
    with pytest.raises(RuntimeError, match="synthetic failure"):
        _write_optimized_png(window, tmp_path / "bad.png")
    window.deleteLater()
    qapp.processEvents()
