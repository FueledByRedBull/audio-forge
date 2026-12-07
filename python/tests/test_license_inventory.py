"""License collection preserves notices without exposing machine paths."""

import hashlib
import json
from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest

import license_inventory
from license_inventory import copy_notices


def test_same_basename_different_notices_are_preserved(tmp_path: Path):
    files = [tmp_path / "one" / "LICENSE", tmp_path / "two" / "LICENSE"]
    for index, file in enumerate(files):
        file.parent.mkdir()
        file.write_text(f"Copyright holder {index}\n", encoding="utf-8")
    destination = tmp_path / "notices"
    notices = copy_notices(files + files, destination)
    assert len(notices) == 2
    for notice in notices:
        file = tmp_path / notice["file"]
        assert file.is_file()
        assert not Path(notice["file"]).is_absolute()
        assert hashlib.sha256(file.read_bytes()).hexdigest() == notice["sha256"]


def test_qt_notices_cover_normalized_wheel_distribution_names(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "1.14.0"\n', encoding="utf-8")
    (tmp_path / "requirements").mkdir()
    (tmp_path / "requirements/runtime.txt").write_text(
        "pyside6-essentials==6.11.1\npyside6-addons==6.11.1\nshiboken6==6.11.1\n",
        encoding="utf-8",
    )
    (tmp_path / "licenses").mkdir()
    notice = tmp_path / "licenses/QtForPython-6.11.1-NOTICES.txt"
    notice.write_text("Complete upstream license collection", encoding="utf-8")
    names = {
        "pyside6-essentials": "PySide6_Essentials",
        "pyside6-addons": "PySide6_Addons",
        "shiboken6": "shiboken6",
    }
    monkeypatch.setattr(license_inventory, "ROOT", tmp_path)
    monkeypatch.setattr(license_inventory.metadata, "distribution", lambda name: SimpleNamespace(
        version="6.11.1", files=[], metadata={"Name": names.get(name, name)},
    ))
    monkeypatch.setattr(license_inventory.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(
        stdout=json.dumps({"resolve": {"nodes": []}, "packages": []}),
    ))
    monkeypatch.setattr(license_inventory, "_deepfilter_rust_components", lambda *args: [])
    monkeypatch.setattr(license_inventory, "load_asset_manifest", lambda *args, **kwargs: SimpleNamespace(assets=[]))
    monkeypatch.setattr(license_inventory, "source_distribution_status", lambda *args: {})
    output = tmp_path / "build/dependency-licenses"
    inventory = license_inventory.build_inventory(output)
    for component in inventory["python_components"]:
        if component["name"] in names.values():
            assert len(component["notices"]) == 1, component["name"]
            bundled = output / component["notices"][0]["file"]
            assert bundled.read_bytes() == notice.read_bytes()


def test_spec_bundles_only_current_verified_notices(tmp_path: Path):
    root = Path(__file__).resolve().parents[2]
    directory = tmp_path / "build" / "dependency-licenses"
    directory.mkdir(parents=True)
    notice = directory / "current.txt"
    notice.write_bytes(b"Current notice")
    (directory / "stale.txt").write_bytes(b"Old cached notice")
    (directory / "inventory.json").write_text(json.dumps({
        "python": {"notices": [{
            "file": notice.name,
            "sha256": hashlib.sha256(notice.read_bytes()).hexdigest(),
        }]},
        "python_components": [], "rust_components": [],
    }), encoding="utf-8")
    stages: dict[str, object] = {
        name: lambda *args, **kwargs: SimpleNamespace(pure=[], scripts=[], binaries=[], datas=[])
        for name in ("Analysis", "PYZ", "EXE", "COLLECT")
    }
    stages["SPECPATH"] = str(tmp_path)
    result = runpy.run_path(str(root / "AudioForge.spec"), init_globals=stages)
    bundled = {Path(path).name for path, _destination in result["datas"]}
    assert {"inventory.json", "current.txt"} <= bundled
    assert "stale.txt" not in bundled
    notice.write_bytes(b"Changed after inventory collection")
    with pytest.raises(ValueError, match="digest mismatch"):
        runpy.run_path(str(root / "AudioForge.spec"), init_globals=stages)


def test_corresponding_source_record_pins_digests_and_verifies_urls(monkeypatch):
    record = license_inventory.corresponding_source_record()
    assert record["schema_version"] == 1
    assert record["release_tag"] == f"v{record['app_version']}"
    assert record["pyside_version"] == license_inventory.PYSIDE_SOURCE["version"]
    by_id = {entry["id"]: entry for entry in record["sources"]}
    assert f"python-pyside6-{record['pyside_version']}" in by_id
    for module in ("qtbase", "qtdeclarative", "qtimageformats", "qtmultimedia", "qtsvg", "qtwayland"):
        entry = by_id[f"qt-{module}-{record['pyside_version']}"]
        assert entry["url"].startswith("https://download.qt.io/")
        assert isinstance(entry["sha256"], str) and len(entry["sha256"]) == 64

    # Every entry — including DeepFilterNet — must carry a non-null 64-hex SHA-256 digest.
    df_entries = [entry for entry in record["sources"] if str(entry["id"]).startswith("deepfilternet-")]
    assert len(df_entries) == 1
    assert "python/tools/build_deepfilter.py" in df_entries[0]["patches_and_recipe"]
    for entry in record["sources"]:
        digest = entry.get("sha256")
        assert isinstance(digest, str) and len(digest) == 64, entry

    class _OkResponse:
        status = 200
        def __enter__(self):
            return self
        def __exit__(self, *_exc):
            return False

    monkeypatch.setattr(license_inventory.urllib.request, "urlopen", lambda *_a, **_k: _OkResponse())
    assert license_inventory.verify_corresponding_source_urls(record) == []

    # Null or malformed SHA-256 digests must fail closed even when HTTP HEAD succeeds.
    broken = {
        **record,
        "sources": [{**record["sources"][0], "sha256": None}],
    }
    digest_errors = license_inventory.verify_corresponding_source_urls(broken)
    assert any("missing or invalid pinned sha256" in err for err in digest_errors)

    def _fail(*_a, **_k):
        raise OSError("404 not found")

    monkeypatch.setattr(license_inventory.urllib.request, "urlopen", _fail)
    errors = license_inventory.verify_corresponding_source_urls(record)
    assert len(errors) == len(record["sources"])


def test_corresponding_source_record_canonicalizes_rc_tag_and_requires_deepfilter_provenance(
    monkeypatch, tmp_path: Path
):
    fake_root = tmp_path
    (fake_root / "requirements").mkdir()
    (fake_root / "requirements/runtime.txt").write_text("PySide6-Essentials==6.11.1\n", encoding="utf-8")
    (fake_root / "pyproject.toml").write_text('[project]\nversion = "1.26.0rc1"\n', encoding="utf-8")
    monkeypatch.setattr(license_inventory, "ROOT", fake_root)
    with pytest.raises(ValueError, match="DeepFilter provenance file is missing"):
        license_inventory.corresponding_source_record()

    df_dir = fake_root / "build-support" / "deepfilter"
    df_dir.mkdir(parents=True)
    (df_dir / "provenance.json").write_text(
        json.dumps({"upstream": {"commit": "d375b2d8309e0935d165700c91da9de862a99c31"}}),
        encoding="utf-8",
    )
    record = license_inventory.corresponding_source_record()
    assert record["release_tag"] == "v1.26.0-rc.1"
