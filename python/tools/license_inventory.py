"""Collect build dependency identities and license texts for the shipped bundle."""

from __future__ import annotations

import argparse
import hashlib
import http.client
from importlib import metadata
import json
from pathlib import Path
import re
import subprocess
import sys
import sysconfig
import tomllib
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

from release_version import parse_version as parse_release_version
from verify_release_assets import load_asset_manifest

ROOT = Path(__file__).resolve().parents[2]
# This repository's GitHub release that hosts a copy of every copyleft source
# archive; the upstream servers can move or regenerate their files.
SOURCE_RELEASE_TAG = "third-party-sources-2026-12"
SOURCE_RELEASE_URL = (
    f"https://github.com/FueledByRedBull/audio-forge/releases/download/{SOURCE_RELEASE_TAG}/"
)
# Larger than any hosted archive (the biggest, GCC's source RPM, is about 66 MB).
MAX_SOURCE_ARCHIVE_BYTES = 256 * 1024 * 1024
_DOWNLOAD_CHUNK_BYTES = 1024 * 1024
_USER_AGENT = "AudioForge-Release-Check/1.0"


def _pinned_version(pattern: str, label: str) -> str:
    runtime_lock = (ROOT / "requirements/runtime.txt").read_text(encoding="utf-8")
    match = re.search(
        rf"^(?:{pattern})==([^\s;\\]+)", runtime_lock, re.MULTILINE | re.IGNORECASE
    )
    if match is None:
        raise ValueError(f"{label} pin not found in requirements/runtime.txt")
    return match.group(1)


def _pinned_pyside_version() -> str:
    return _pinned_version("PySide6|PySide6-Essentials", "PySide6")


PYSIDE_SOURCE = {"version": _pinned_pyside_version()}
PYSIDE_SHA256_BY_VERSION = {
    "6.11.1": "6ffd9835bb0dd2c56f061d62f1616bb1707cfc0202b80e3165d6be087f3965e2",
}
DEEPFILTER_ARCHIVE_SHA256_BY_COMMIT = {
    "d375b2d8309e0935d165700c91da9de862a99c31": "49471f3633a24c097d82f3b0d2dbd83a0c1bac3e2f6f6c9a675ef0020ebe5c51",
}
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
QT_SHIPPED_MODULES = (
    (
        "qtbase",
        "Qt base (Core, Gui, Network, Widgets, DBus, Windows and xcb platform plugins)",
        {"6.11.1": "d9594a31228aa23ad6b531719a29b45f0f3989fe6c136d45767ea179f233c1ac"},
    ),
    (
        "qtdeclarative",
        "Qt QML and Qt Quick (Controls, Layouts, Effects, Dialogs) used by AudioForge windows",
        {"6.11.1": "52e670f670b0304f534b24f98c47ceb8a41bb710464414ebc9527ec71cc86aa4"},
    ),
    (
        "qtimageformats",
        "Qt image format plugins shipped in the Windows bundle",
        {"6.11.1": "b2bf6c6845ac175ed7f819145483ba4676f617aaa6a5012c8efee63c8bbac413"},
    ),
    (
        "qtmultimedia",
        "Qt Multimedia core and audio backends",
        {"6.11.1": "390f8e52ddee3aca5c4de7eead900c84c4fa61ff6d1f0ebea9c7543365c09b0a"},
    ),
    (
        "qtsvg",
        "Qt SVG and icon/image plugins",
        {"6.11.1": "7f3cf02f4824bf03c2c5859ea6db173bf1482a1daf24e6cdf7bc78cfa26a8a94"},
    ),
    (
        "qtwayland",
        "Qt Wayland client and platform plugins shipped in the Linux bundle",
        {"6.11.1": "95788aa502f75441d4edf65932b235f76523084e13dbbb7b9ee2d207b32bd9b3"},
    ),
)
# NumPy's manylinux wheel ships libgfortran and libquadmath in numpy.libs. Their
# debug links name AlmaLinux 8's gcc 8.5.0-28.el8_10.alma.1 build, whose source
# RPM is recorded here per NumPy version; a new NumPy pin needs its own check.
GCC_RUNTIME_SOURCE_BY_NUMPY = {
    "2.5.1": {
        "version": "8.5.0-28.el8_10.alma.1",
        "upstream_url": (
            "https://repo.almalinux.org/vault/8.10/BaseOS/Source/Packages/"
            "gcc-8.5.0-28.el8_10.alma.1.src.rpm"
        ),
        "sha256": "c94dbbd2cd6d5d01a5a6822ea18f8ce34942c25a80e17b4682d547d5e652dbd0",
    },
}
# The Cargo target each release platform builds, for resolving its dependency graph.
CARGO_TARGETS = {"windows": "x86_64-pc-windows-msvc", "linux": "x86_64-unknown-linux-gnu"}


def _deepfilter_rust_components(
    output: Path,
    existing: set[tuple[str, str]],
    cargo_target: str = CARGO_TARGETS["windows"],
) -> list[dict[str, Any]]:
    """Collect notices from the exact C API workspace used for the DeepFilter library."""
    provenance_path = ROOT / "build-support" / "deepfilter" / "provenance.json"
    try:
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        commit = provenance["upstream"]["commit"]
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"DeepFilter provenance is unreadable: {exc}") from exc
    workspace = ROOT / "target" / "deepfilter-build" / f"workspace-{commit}"
    manifest_path = workspace / "Cargo.toml"
    if not manifest_path.is_file():
        raise ValueError(
            "DeepFilter build workspace is missing; run build_deepfilter.ps1 before packaging"
        )
    try:
        cargo = json.loads(
            subprocess.run(
                [
                    "cargo",
                    "metadata",
                    "--locked",
                    "--format-version",
                    "1",
                    "--filter-platform",
                    cargo_target,
                    "--manifest-path",
                    str(manifest_path),
                    "--no-default-features",
                    "--features",
                    "capi",
                ],
                cwd=workspace,
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
            ).stdout
        )
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not resolve the DeepFilter Cargo graph: {exc}") from exc
    resolved = {node["id"] for node in cargo["resolve"]["nodes"]}
    components: list[dict[str, Any]] = []
    for package in sorted(cargo["packages"], key=lambda item: (item["name"], item["version"])):
        key = (str(package["name"]).casefold(), str(package["version"]))
        if package["id"] not in resolved or key in existing:
            continue
        directory = Path(package["manifest_path"]).parent
        paths = [path for path in directory.rglob("*") if _notice_name(path) and path.is_file()]
        if package["name"] == "deep_filter":
            source = f"https://github.com/Rikorose/DeepFilterNet/commit/{commit}"
        else:
            source = f"https://crates.io/crates/{package['name']}/{package['version']}"
        components.append(
            {
                "name": package["name"],
                "version": package["version"],
                "license": package.get("license"),
                "source": source,
                "notices": copy_notices(
                    paths,
                    output / f"rust-deepfilter-{package['name']}-{package['version']}",
                ),
            }
        )
        existing.add(key)
    return components


def _hosted(upstream_url: str) -> dict[str, str]:
    """The hosted copy's URL, under the upstream file name, and where it came from."""
    return {"url": SOURCE_RELEASE_URL + upstream_url.rsplit("/", 1)[1], "upstream_url": upstream_url}


def corresponding_source_record() -> dict[str, Any]:
    """Return exact release-scoped corresponding source URLs for LGPL/copyleft components."""
    pyside_version = _pinned_pyside_version()
    minor_series = ".".join(pyside_version.split(".")[:2])
    numpy_version = _pinned_version("numpy", "NumPy")
    gcc_runtime = GCC_RUNTIME_SOURCE_BY_NUMPY.get(numpy_version)
    if gcc_runtime is None:
        raise ValueError(
            f"No GCC runtime source is recorded for NumPy {numpy_version}; check which "
            "libgfortran and libquadmath its manylinux wheel ships in numpy.libs"
        )
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    app_version = str(project["project"]["version"])

    sources: list[dict[str, Any]] = [
        {
            "id": f"python-pyside6-{pyside_version}",
            "name": "PySide6 / shiboken6 (Qt for Python)",
            "version": pyside_version,
            "license": "LGPL-3.0-only",
            **_hosted(
                "https://download.qt.io/official_releases/QtForPython/pyside6/"
                f"PySide6-{pyside_version}-src/pyside-setup-everywhere-src-{pyside_version}.tar.xz"
            ),
            "sha256": PYSIDE_SHA256_BY_VERSION.get(pyside_version),
            "notice": f"licenses/QtForPython-{pyside_version}-NOTICES.txt",
        }
    ]
    for module, description, sha_map in QT_SHIPPED_MODULES:
        sources.append(
            {
                "id": f"qt-{module}-{pyside_version}",
                "name": f"Qt {module}",
                "description": description,
                "version": pyside_version,
                "license": "LGPL-3.0-only",
                **_hosted(
                    f"https://download.qt.io/official_releases/qt/{minor_series}/{pyside_version}/"
                    f"submodules/{module}-everywhere-src-{pyside_version}.tar.xz"
                ),
                "sha256": sha_map.get(pyside_version),
                "notice": f"licenses/QtForPython-{pyside_version}-NOTICES.txt",
            }
        )
    sources.append(
        {
            "id": f"gcc-runtime-{gcc_runtime['version']}",
            "name": "GCC (libgfortran and libquadmath runtimes)",
            "description": f"Source of the copies in NumPy {numpy_version}'s Linux wheel; Linux bundle only",
            "version": gcc_runtime["version"],
            "license": "GPL-3.0-or-later WITH GCC-exception-3.1; LGPL-2.1-or-later (libquadmath)",
            **_hosted(gcc_runtime["upstream_url"]),
            "sha256": gcc_runtime["sha256"],
            "notice": "licenses/THIRD_PARTY_NOTICES.md",
        }
    )

    provenance_path = ROOT / "build-support" / "deepfilter" / "provenance.json"
    if not provenance_path.is_file():
        raise ValueError(f"Required DeepFilter provenance file is missing: {provenance_path}")
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    commit = provenance["upstream"]["commit"]
    archive_sha256 = (
        provenance["upstream"].get("archive_sha256")
        or DEEPFILTER_ARCHIVE_SHA256_BY_COMMIT.get(commit)
    )
    sources.append(
        {
            "id": f"deepfilternet-{commit[:12]}",
            "name": "DeepFilterNet",
            "version": commit,
            "license": "MIT OR Apache-2.0",
            "url": f"https://codeload.github.com/Rikorose/DeepFilterNet/tar.gz/{commit}",
            "sha256": archive_sha256,
            "patches_and_recipe": [
                "build-support/deepfilter/provenance.json",
                "build_deepfilter.ps1",
                "python/tools/build_deepfilter.py",
                "build_linux.sh",
            ],
        }
    )

    return {
        "schema_version": 1,
        "app_version": app_version,
        "release_tag": parse_release_version(app_version).tag,
        "pyside_version": pyside_version,
        "build_instructions": "RELEASING.md",
        "sources": sources,
    }


def verify_corresponding_source_urls(
    record: dict[str, Any], *, timeout: float = 15.0
) -> list[str]:
    """Verify every corresponding-source entry has a pinned SHA-256 and HTTP 2xx URL."""
    errors: list[str] = []
    sources = record.get("sources")
    if not isinstance(sources, list) or not sources:
        return ["corresponding-source manifest contains no sources"]
    for entry in sources:
        entry_id = entry.get("id")
        digest = entry.get("sha256")
        if not isinstance(digest, str) or _SHA256_RE.fullmatch(digest.lower()) is None:
            errors.append(f"{entry_id}: missing or invalid pinned sha256 digest ({digest!r})")
        url = str(entry.get("url") or "")
        if not url.startswith("https://"):
            errors.append(f"{entry_id}: non-HTTPS source URL {url!r}")
            continue
        request = urllib.request.Request(
            url,
            method="HEAD",
            headers={"User-Agent": _USER_AGENT},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                status = getattr(response, "status", 200)
                if not 200 <= int(status) < 400:
                    errors.append(f"{entry_id}: HTTP {status} for {url}")
        except (OSError, urllib.error.URLError, ValueError) as exc:
            errors.append(f"{entry_id}: failed to verify {url}: {exc}")
    return errors


def verify_hosted_source_hashes(
    record: dict[str, Any],
    *,
    opener: Callable[..., Any] = urllib.request.urlopen,
    timeout: float = 60.0,
    max_bytes: int = MAX_SOURCE_ARCHIVE_BYTES,
) -> list[str]:
    """Download every hosted copyleft archive and compare its SHA-256 with the pin.

    Entries without ``upstream_url`` are upstream links that this project does
    not host, so they are not downloaded. The body is hashed as it streams.
    """
    errors: list[str] = []
    for entry in record.get("sources") or []:
        if "upstream_url" not in entry:
            continue
        entry_id, url = entry.get("id"), str(entry.get("url"))
        digest = hashlib.sha256()
        size = 0
        request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
        try:
            with opener(request, timeout=timeout) as response:
                for chunk in iter(lambda: response.read(_DOWNLOAD_CHUNK_BYTES), b""):
                    size += len(chunk)
                    if size > max_bytes:
                        break
                    digest.update(chunk)
        except (OSError, ValueError, http.client.HTTPException) as exc:
            # HTTPException covers a body cut short (IncompleteRead), which is not an OSError.
            errors.append(f"{entry_id}: could not download {url}: {exc!r}")
            continue
        if size > max_bytes:
            errors.append(f"{entry_id}: {url} is larger than the {max_bytes}-byte limit")
        elif digest.hexdigest() != entry.get("sha256"):
            errors.append(
                f"{entry_id}: {url} has SHA-256 {digest.hexdigest()}, "
                f"but the pinned digest is {entry.get('sha256')}"
            )
    return errors


def copy_notices(paths: list[Path], destination: Path) -> list[dict[str, str]]:
    """Retain every distinct notice, including equal basenames in subdirectories."""
    notices = []
    seen: set[str] = set()
    for path in sorted(paths):
        if not path.is_file():
            continue
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        destination.mkdir(parents=True, exist_ok=True)
        name = f"{digest[:16]}-{path.name}"
        (destination / name).write_bytes(data)
        notices.append({"file": f"{destination.name}/{name}", "sha256": digest})
    return notices


def _notice_name(path: Path) -> bool:
    return path.name.lower().startswith(("license", "copying", "copyright", "notice"))


def build_inventory(output: Path, platform: str = "windows") -> dict[str, Any]:
    from packaging.markers import Marker

    output.mkdir(parents=True, exist_ok=True)
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    # Keep only the pins whose environment marker holds on the target platform.
    target = {"sys_platform": "win32" if platform == "windows" else platform}
    locked = {
        name: version
        for name, version, marker in re.findall(
            # A regular expression: its operator runs are not obfuscated code.
            r"^([A-Za-z0-9_.-]+)==([^\s;\\]+)(?:\s*;\s*([^\\\n]*?))?\s*\\?$",  # nosemgrep: generic-obfuscation-operators
            (ROOT / "requirements/runtime.txt").read_text(encoding="utf-8"),
            re.MULTILINE,
        )
        if not marker or Marker(marker).evaluate(target)
    }
    names = set(locked)
    # These supply the frozen bootloader and Windows taskbar extension payloads.
    names.update(("pyinstaller", "pywin32") if platform == "windows" else ("pyinstaller",))
    python_components = []
    for name in sorted(names, key=str.casefold):
        dist = metadata.distribution(name)
        if name in locked and dist.version != locked[name]:
            raise ValueError(f"{name}: installed version does not match runtime lock")
        component = f"python-{dist.metadata['Name']}-{dist.version}"
        files = [Path(str(dist.locate_file(file))) for file in (dist.files or [])
                 if _notice_name(Path(str(file)))]
        python_components.append({
            "name": dist.metadata["Name"], "version": dist.version,
            "license": dist.metadata.get("License-Expression") or dist.metadata.get("License"),
            "source": f"https://pypi.org/project/{name}/{dist.version}/#files",
            "notices": copy_notices(files, output / component),
        })

    qt_notice = ROOT / "licenses" / f"QtForPython-{PYSIDE_SOURCE['version']}-NOTICES.txt"
    if not qt_notice.is_file():
        raise ValueError(f"Required Qt/PySide license collection is missing: {qt_notice.name}")
    qt_notices = copy_notices([qt_notice], output / "qt-for-python")
    for component in python_components:
        if str(component["name"]).replace("_", "-").casefold() in {
            "pyside6-essentials", "pyside6-addons", "shiboken6",
        }:
            component["notices"].extend(qt_notices)

    cargo = json.loads(subprocess.run(
        ["cargo", "metadata", "--locked", "--format-version", "1",
         "--filter-platform", CARGO_TARGETS[platform], "--features", "extension-module"],
        cwd=ROOT, check=True, capture_output=True, text=True, encoding="utf-8",
    ).stdout)
    resolved = {node["id"] for node in cargo["resolve"]["nodes"]}
    rust_components = []
    for package in sorted(cargo["packages"], key=lambda item: (item["name"], item["version"])):
        if package["id"] not in resolved or package["name"] == "mic_eq_core":
            continue
        directory = Path(package["manifest_path"]).parent
        paths = [path for path in directory.rglob("*") if _notice_name(path) and path.is_file()]
        rust_components.append({
            "name": package["name"], "version": package["version"],
            "license": package["license"],
            "source": f"https://crates.io/crates/{package['name']}/{package['version']}",
            "notices": copy_notices(paths, output / f"rust-{package['name']}-{package['version']}"),
        })
    existing_rust = {
        (str(component["name"]).casefold(), str(component["version"]))
        for component in rust_components
    }
    rust_components.extend(
        _deepfilter_rust_components(output, existing_rust, CARGO_TARGETS[platform])
    )
    runtime = load_asset_manifest(ROOT / "release-assets.json", platform=platform)
    # Windows CPython keeps its license at the prefix root, POSIX builds beside the stdlib.
    python_license = (
        Path(sys.base_prefix) / "LICENSE.txt"
        if platform == "windows"
        else Path(sysconfig.get_paths()["stdlib"]) / "LICENSE.txt"
    )
    corresponding_source = corresponding_source_record()["sources"]
    inventory = {
        "schema_version": 1, "version": project["project"]["version"],
        "distribution_license": "MIT; bundled components retain their individual licenses", "original_source_license": "MIT",
        "scope": (
            "Locked Python runtime, frozen bootloader, Windows extension, and resolved Windows Rust build graph; Rust entries can include build-only dependencies."
            if platform == "windows"
            else "Locked Python runtime, frozen bootloader, Linux extension, and resolved Linux Rust build graph; Rust entries can include build-only dependencies."
        ),
        "python": {"version": sys.version.split()[0], "source": f"https://www.python.org/downloads/release/python-{sys.version_info.major}{sys.version_info.minor}{sys.version_info.micro}/",
                   "notices": copy_notices([python_license], output / "cpython")},
        "python_components": python_components, "rust_components": rust_components,
        "native_assets": list(runtime.assets),
        "corresponding_source": corresponding_source,
    }
    (output / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
    return inventory


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build" / "dependency-licenses")
    parser.add_argument("--platform", choices=sorted(CARGO_TARGETS), default="windows")
    parser.add_argument(
        "--write-corresponding-source",
        type=Path,
        default=None,
        help="Write the release-scoped corresponding-source manifest JSON and exit",
    )
    parser.add_argument(
        "--verify-source-urls",
        action="store_true",
        help="Send HTTP HEAD requests to verify every corresponding-source URL is reachable",
    )
    parser.add_argument(
        "--verify-source-hashes",
        action="store_true",
        help=f"Download every archive hosted on the {SOURCE_RELEASE_TAG} release and check its SHA-256",
    )
    args = parser.parse_args()
    if args.write_corresponding_source is not None or args.verify_source_urls or args.verify_source_hashes:
        record = corresponding_source_record()
        errors = verify_corresponding_source_urls(record) if args.verify_source_urls else []
        if args.verify_source_hashes:
            errors += verify_hosted_source_hashes(record)
        if errors:
            for error in errors:
                print(f"ERROR: {error}", file=sys.stderr)
            return 1
        if args.write_corresponding_source is not None:
            args.write_corresponding_source.parent.mkdir(parents=True, exist_ok=True)
            args.write_corresponding_source.write_text(
                json.dumps(record, indent=2) + "\n", encoding="utf-8"
            )
            print(
                f"Wrote corresponding-source record ({len(record['sources'])} sources) "
                f"-> {args.write_corresponding_source}"
            )
        return 0
    output = args.output.resolve()
    # Generated notices are build inputs; refuse to overwrite a source directory.
    if not output.is_relative_to(ROOT / "build") or output == ROOT / "build":
        parser.error("--output must be a subdirectory of the repository build directory")
    inventory = build_inventory(output, args.platform)
    print(f"Collected {len(inventory['python_components'])} Python and "
          f"{len(inventory['rust_components'])} Rust dependency records")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
