"""License collection preserves notices without exposing machine paths."""

from email.message import Message
import hashlib
import http.client
import io
import json
from pathlib import Path
import re
import runpy
from types import SimpleNamespace
import urllib.error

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
    monkeypatch.setattr(license_inventory, "load_asset_manifest", lambda *args, **kwargs: SimpleNamespace(assets=[]))
    monkeypatch.setattr(license_inventory, "corresponding_source_record", lambda: {"sources": []})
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
        assert entry["upstream_url"].startswith("https://download.qt.io/")
        assert isinstance(entry["sha256"], str) and len(entry["sha256"]) == 64

    # Every entry — including DeepFilterNet — must carry a non-null 64-hex SHA-256 digest.
    df_entries = [entry for entry in record["sources"] if str(entry["id"]).startswith("deepfilternet-")]
    assert len(df_entries) == 1
    assert "python/tools/optimize_deepfilter_onnx.py" in df_entries[0]["patches_and_recipe"]
    assert "release-assets.json" in df_entries[0]["patches_and_recipe"]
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
    (fake_root / "requirements/runtime.txt").write_text(
        "numpy==2.5.1\nPySide6-Essentials==6.11.1\n", encoding="utf-8"
    )
    (fake_root / "pyproject.toml").write_text('[project]\nversion = "1.26.0rc1"\n', encoding="utf-8")
    monkeypatch.setattr(license_inventory, "ROOT", fake_root)
    with pytest.raises(ValueError, match="manifest could not be read"):
        license_inventory.corresponding_source_record()

    (fake_root / "release-assets.json").write_text(
        json.dumps(
            {
                "assets": [
                    {
                        "path": "models/DeepFilterNet3_ort.afdf",
                        "sha256": "0" * 64,
                        "source": "https://raw.githubusercontent.com/Rikorose/DeepFilterNet/d375b2d8309e0935d165700c91da9de862a99c31/models/DeepFilterNet3_onnx.tar.gz",
                        "origin": {
                            "status": "derived-upstream-model",
                            "commit": "d375b2d8309e0935d165700c91da9de862a99c31",
                            "upstream_size": 7983136,
                            "upstream_sha256": "c94d91f70911001c946e0fabb4aa9adc37045f45a03b56008cb0c8244cb63616",
                            "builder": "python/tools/optimize_deepfilter_onnx.py",
                            "quantize_decoders_qint8": False,
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    record = license_inventory.corresponding_source_record()
    assert record["release_tag"] == "v1.26.0-rc.1"

    (fake_root / "requirements/runtime.txt").write_text(
        "numpy==9.9.9\nPySide6-Essentials==6.11.1\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="No GCC runtime source is recorded for NumPy 9.9.9"):
        license_inventory.corresponding_source_record()


def _copyleft(entry: dict) -> bool:
    return str(entry["id"]).startswith(("python-pyside6-", "qt-", "gcc-runtime-"))


def test_copyleft_sources_are_hosted_on_this_projects_source_release():
    record = license_inventory.corresponding_source_record()
    prefix = (
        "https://github.com/FueledByRedBull/audio-forge/releases/download/"
        f"{license_inventory.SOURCE_RELEASE_TAG}/"
    )
    copyleft = [entry for entry in record["sources"] if _copyleft(entry)]
    # PySide6, six Qt submodules and the GCC runtimes NumPy's Linux wheel ships.
    assert len(copyleft) == 8
    assert any(entry["id"].startswith("gcc-runtime-") for entry in copyleft)
    for entry in copyleft:
        assert entry["url"] == prefix + entry["upstream_url"].rsplit("/", 1)[1], entry["id"]
        assert entry["upstream_url"].startswith("https://") and prefix not in entry["upstream_url"]
        assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]), entry["id"]
    for entry in record["sources"]:
        if not _copyleft(entry):
            assert "upstream_url" not in entry and not entry["url"].startswith(prefix), entry["id"]


class _Body(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()
        return False


def _hash_record(*entries: tuple[str, bytes]) -> tuple[dict, dict[str, bytes]]:
    hosted = license_inventory.SOURCE_RELEASE_URL
    sources = [
        {"id": name, "url": hosted + f"{name}.tar.xz", "upstream_url": f"https://example.org/{name}.tar.xz",
         "sha256": hashlib.sha256(data).hexdigest()}
        for name, data in entries
    ]
    sources.append({"id": "deepfilternet", "url": "https://example.org/df.tar.gz", "sha256": "0" * 64})
    return {"sources": sources}, {hosted + f"{name}.tar.xz": data for name, data in entries}


def _opener(bodies: dict[str, bytes], requested: list[str]):
    def open_url(request, timeout):
        assert timeout > 0
        requested.append(request.full_url)
        return _Body(bodies[request.full_url])

    return open_url


def test_hosted_source_hashes_match_the_downloaded_bytes():
    record, bodies = _hash_record(("qtbase", b"qtbase source"), ("gcc", b"gcc source"))
    requested: list[str] = []
    errors = license_inventory.verify_hosted_source_hashes(record, opener=_opener(bodies, requested))
    assert errors == []
    # Only the hosted copyleft entries are downloaded, never the upstream-only ones.
    assert requested == list(bodies)


def test_a_changed_byte_fails_and_names_the_entry():
    record, bodies = _hash_record(("qtbase", b"qtbase source"), ("gcc", b"gcc source"))
    bodies[record["sources"][1]["url"]] = b"gcc sourcE"
    errors = license_inventory.verify_hosted_source_hashes(record, opener=_opener(bodies, []))
    assert len(errors) == 1
    assert errors[0].startswith("gcc: ") and "pinned digest" in errors[0]


def test_an_http_error_fails_the_entry():
    record, _bodies = _hash_record(("qtbase", b"qtbase source"))

    def not_found(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 404, "Not Found", Message(), None)

    errors = license_inventory.verify_hosted_source_hashes(record, opener=not_found)
    assert len(errors) == 1
    assert errors[0].startswith("qtbase: could not download") and "404" in errors[0]


def test_a_download_cut_short_fails_its_entry_and_the_rest_are_still_checked():
    record, bodies = _hash_record(("qtbase", b"qtbase source"), ("gcc", b"gcc source"))

    class _CutShort(_Body):
        def read(self, *_args):
            raise http.client.IncompleteRead(b"qtbase", 7)

    def open_url(request, timeout):
        if request.full_url.endswith("qtbase.tar.xz"):
            return _CutShort()
        return _Body(bodies[request.full_url])

    errors = license_inventory.verify_hosted_source_hashes(record, opener=open_url)
    assert len(errors) == 1
    assert errors[0].startswith("qtbase: could not download") and "IncompleteRead" in errors[0]


def test_a_body_over_the_size_limit_fails():
    record, bodies = _hash_record(("qtbase", b"x" * 64))
    errors = license_inventory.verify_hosted_source_hashes(
        record, opener=_opener(bodies, []), max_bytes=10
    )
    assert errors == [f"qtbase: {record['sources'][0]['url']} is larger than the 10-byte limit"]


def test_writing_and_both_verifications_run_in_one_call(monkeypatch, tmp_path, capsys):
    calls: list[str] = []
    monkeypatch.setattr(
        license_inventory, "verify_corresponding_source_urls", lambda record: calls.append("urls") or []
    )
    monkeypatch.setattr(
        license_inventory, "verify_hosted_source_hashes", lambda record: calls.append("hashes") or []
    )
    output = tmp_path / "CORRESPONDING-SOURCE.json"
    argv = ["license_inventory.py", "--write-corresponding-source", str(output),
            "--verify-source-urls", "--verify-source-hashes"]
    monkeypatch.setattr(license_inventory.sys, "argv", argv)
    assert license_inventory.main() == 0
    assert calls == ["urls", "hashes"]
    assert json.loads(output.read_text(encoding="utf-8"))["sources"]

    output.unlink()
    monkeypatch.setattr(
        license_inventory, "verify_hosted_source_hashes", lambda record: ["gcc: digest differs"]
    )
    assert license_inventory.main() == 1
    assert "ERROR: gcc: digest differs" in capsys.readouterr().err
    assert not output.exists()
