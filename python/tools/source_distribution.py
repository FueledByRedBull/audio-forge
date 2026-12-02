"""Create and hydrate the corresponding-source manifest for a release build.

The manifest is deliberately separate from ``license_inventory.py``.  The
inventory records notices found in the build environment; this tool records
the exact source archives and hashes needed to reconstruct the distributed
runtime.  A manifest can remain incomplete while a native binary still lacks
reproducible source provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
from typing import Any, Iterable
from urllib.parse import urljoin, urlparse
import urllib.error
import urllib.request
import tomllib

from verify_release_assets import load_asset_manifest, sha256_file as _sha256


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "licenses" / "source-manifest.json"
DEFAULT_SOURCE_DIR = ROOT / "build" / "source-distribution"
PYPI_JSON = "https://pypi.org/pypi/{name}/{version}/json"
TRUSTED_SOURCE_HOSTS = frozenset(
    {
        "archive.mesa3d.org",
        "api.nuget.org",
        "codeload.github.com",
        "crates.io",
        "download.qt.io",
        "files.pythonhosted.org",
        "github.com",
        "musl.libc.org",
        "release-assets.githubusercontent.com",
        "raw.githubusercontent.com",
        "static.crates.io",
        "qt.mirror.constant.com",
        "repo.almalinux.org",
        "vault.almalinux.org",
        "wiki.qt.io",
        "www.openssl.org",
        "www.python.org",
        "pypi.org",
    }
)
EXPECTED_CPYTHON_VERSION = "3.13.17"
# The largest pinned source archive is the ONNX Runtime tarball at about 283 MB.
DOWNLOAD_MAX_BYTES = 512 * 1024 * 1024
PYPI_SDIST_PACKAGES = (
    ("numpy", "NumPy"),
    ("pyinstaller", "PyInstaller"),
)

PYSIDE_PACKAGES = (
    "PySide6-Essentials",
    "PySide6-Addons",
    "shiboken6",
)
PYSIDE_SOURCE = {'version': '6.11.1',
 'filename': 'pyside-setup-everywhere-src-6.11.1.tar.xz',
 'url': 'https://qt.mirror.constant.com/official_releases/QtForPython/pyside6/PySide6-6.11.1-src/pyside-setup-everywhere-src-6.11.1.tar.xz',
 'sha256': '6ffd9835bb0dd2c56f061d62f1616bb1707cfc0202b80e3165d6be087f3965e2',
 'source_of_truth': 'https://download.qt.io/official_releases/QtForPython/pyside6/PySide6-6.11.1-src/pyside-setup-everywhere-src-6.11.1.tar.xz.mirrorlist'}

PYWIN32_SOURCE = {
    "name": "pywin32",
    "version": "311",
    "filename": "pywin32-b311.tar.gz",
    "url": "https://github.com/mhammond/pywin32/archive/refs/tags/b311.tar.gz",
    "sha256": "4ae3f0d4adacc331733fe1204f7f93b8654615ca325adfc9eb6c67198246a91b",
    "source_of_truth": "https://github.com/mhammond/pywin32/tree/b311",
}

PYTHON_SOURCE = {
    "name": "CPython",
    "filename_template": "Python-{version}.tar.xz",
    "url_template": "https://www.python.org/ftp/python/{version}/Python-{version}.tar.xz",
    "sha256_by_version": {
        "3.13.17": "6020bd10aff3bf4821be16f088ebb1591beb7b811dcd8fab1da8f7c22a7b27e7",
    },
}

QT_MODULE_SOURCES = ({'module': 'qtbase',
  'description': 'Qt base (Core, Gui, Network, Widgets, DBus, Windows and xcb platform plugins)',
  'sha256': 'd9594a31228aa23ad6b531719a29b45f0f3989fe6c136d45767ea179f233c1ac'},
 {'module': 'qtdeclarative',
  'description': "Qt QML and Qt Quick (Controls, Layouts, Effects, Dialogs, labs FolderListModel) used by the app's windows",
  'sha256': '52e670f670b0304f534b24f98c47ceb8a41bb710464414ebc9527ec71cc86aa4'},
 {'module': 'qtimageformats',
  'description': 'Qt image format plugins shipped in the Windows bundle',
  'sha256': 'b2bf6c6845ac175ed7f819145483ba4676f617aaa6a5012c8efee63c8bbac413'},
 {'module': 'qtmultimedia',
  'description': 'Qt Multimedia core and the Windows and PulseAudio audio backends used by QAudioSink',
  'sha256': '390f8e52ddee3aca5c4de7eead900c84c4fa61ff6d1f0ebea9c7543365c09b0a'},
 {'module': 'qtsvg',
  'description': 'Qt SVG and its icon engine and image plugins shipped in the Linux bundle',
  'sha256': '7f3cf02f4824bf03c2c5859ea6db173bf1482a1daf24e6cdf7bc78cfa26a8a94'},
 {'module': 'qtwayland',
  'description': 'Qt Wayland client and platform plugins shipped in the Linux bundle',
  'sha256': '95788aa502f75441d4edf65932b235f76523084e13dbbb7b9ee2d207b32bd9b3'})
QT_SOURCE = {
    "filename_template": "{module}-everywhere-src-{version}.tar.xz",
    "url_template": (
        "https://qt.mirror.constant.com/official_releases/qt/{minor}/{version}/"
        "submodules/{module}-everywhere-src-{version}.tar.xz"
    ),
}

DEEPFILTER_SOURCE = {
    "name": "DeepFilterNet",
    "version": "d375b2d8309e0935d165700c91da9de862a99c31",
    "filename": "DeepFilterNet-d375b2d8309e0935d165700c91da9de862a99c31.tar.gz",
    "url": (
        "https://codeload.github.com/Rikorose/DeepFilterNet/"
        "tar.gz/d375b2d8309e0935d165700c91da9de862a99c31"
    ),
    "sha256": "49471f3633a24c097d82f3b0d2dbd83a0c1bac3e2f6f6c9a675ef0020ebe5c51",
    "source_of_truth": "https://github.com/Rikorose/DeepFilterNet/commit/d375b2d8309e0935d165700c91da9de862a99c31",
    "license_paths": [
        "DeepFilterNet-d375b2d8309e0935d165700c91da9de862a99c31/LICENSE",
        "DeepFilterNet-d375b2d8309e0935d165700c91da9de862a99c31/LICENSE-APACHE",
        "DeepFilterNet-d375b2d8309e0935d165700c91da9de862a99c31/LICENSE-MIT",
    ],
}

DEEPFILTER_TRACT_SOURCE = {
    "name": "tract-linalg (patched build input)",
    "version": "0.21.17",
    "filename": "tract-linalg-0.21.17.crate",
    "url": "https://crates.io/api/v1/crates/tract-linalg/0.21.17/download",
    "sha256": "5a4f0f9c134fa f99e3cf78b46d797398982e04ad46a3ad5223bcf8c0bd4af360".replace(" ", ""),
    "source_of_truth": "https://crates.io/crates/tract-linalg/0.21.17",
    "license_paths": [
        "tract-linalg-0.21.17/LICENSE",
        "tract-linalg-0.21.17/LICENSE-APACHE",
        "tract-linalg-0.21.17/LICENSE-MIT",
    ],
}

CPYTHON_EXTERNAL_SOURCES = (
    {
        "name": "bzip2",
        "version": "1.0.8",
        "sha256": "ab8d1b0cc087c20d4c32c0e4fcf7d0c733a95da12cedc6d63b3f0a9af07427e2",
        "license": "bzip2-1.0.8 license",
        "license_paths": ["cpython-source-deps-bzip2-1.0.8/LICENSE"],
    },
    {
        "name": "libffi",
        "version": "3.4.4",
        "sha256": "9d802681adfea27d84cae0487a785fb9caa925bdad44c401b364c59ab2b8edda",
        "license": "MIT",
        "license_paths": [
            "cpython-source-deps-libffi-3.4.4/LICENSE",
            "cpython-source-deps-libffi-3.4.4/LICENSE-BUILDTOOLS",
        ],
    },
    {
        "name": "openssl",
        "version": "3.5.9",
        "sha256": "d6cf0d9a651f25fe506f6b3dc133a80b9b79a0bc565f570dcf8fdbd597551485",
        "license": "Apache-2.0",
        "license_paths": ["cpython-source-deps-openssl-3.5.9/LICENSE.txt"],
    },
    {
        "name": "mpdecimal",
        "version": "4.0.0",
        "sha256": "338fac3fb8cdd60f406b6326431338756f58a8af94229ffd9bf1e7c2b1ad71ca",
        "license": "BSD-2-Clause",
        "license_paths": ["cpython-source-deps-mpdecimal-4.0.0/COPYRIGHT.txt"],
    },
    {
        "name": "sqlite",
        "version": "3.50.4.0",
        "sha256": "fb5ab81f27612b0a7b4861ba655906c76dc85ee969e7a4905d2075aff931e8d0",
        "license": "Public Domain",
    },
    {
        "name": "xz",
        "version": "5.2.5",
        "sha256": "a15c168e39e87d750c3dc766edc7f19bdda57dacf01e509678467eace91ad282",
        "license": "Public Domain, LGPL-2.1-or-later, GPL-2.0-or-later, GPL-3.0-or-later",
        "license_paths": [
            "cpython-source-deps-xz-5.2.5/COPYING",
            "cpython-source-deps-xz-5.2.5/COPYING.GPLv2",
            "cpython-source-deps-xz-5.2.5/COPYING.GPLv3",
            "cpython-source-deps-xz-5.2.5/COPYING.LGPLv2.1",
        ],
    },
    {
        "name": "zlib",
        "version": "1.3.1",
        "sha256": "e3f3fb32564952006eb18b091ca8464740e5eca29d328cfb0b2da22768e0b638",
        "license": "Zlib",
        "license_paths": ["cpython-source-deps-zlib-1.3.1/LICENSE"],
    },
)

# The official CPython 3.13.17 Windows build resolves these exact source-deps
# tags from PCbuild/get_externals.bat.  OpenSSL belongs to that graph; a
# separate older OpenSSL archive would falsely describe the shipped runtime.

ONNXRUNTIME_SOURCE = {
    "id": "onnxruntime-source-a83fc4d58cb4",
    "name": "ONNX Runtime",
    "version": "1.23.2",
    "filename": "onnxruntime-a83fc4d58cb48eb68890dd689f94f28288cf2278.tar.gz",
    # codeload.github.com no longer serves this commit; the mirror is the same
    # bytes, recovered from the v1.23.0 source bundle and bound by sha256.
    "url": "https://github.com/FueledByRedBull/audio-forge/releases/download/third-party-sources/onnxruntime-a83fc4d58cb48eb68890dd689f94f28288cf2278.tar.gz",
    "sha256": "7270fab0d96d964959b35648014230c00fa2a9cb98df087e5fd5c2b2c24c8085",
    "source_of_truth": "https://github.com/microsoft/onnxruntime/commit/a83fc4d58cb48eb68890dd689f94f28288cf2278",
    "license": "MIT",
    "license_paths": [
        "onnxruntime-a83fc4d58cb48eb68890dd689f94f28288cf2278/LICENSE",
        "onnxruntime-a83fc4d58cb48eb68890dd689f94f28288cf2278/ThirdPartyNotices.txt",
    ],
    "build_role": "exact CPU ONNX Runtime source corresponding to the pinned Windows and Linux packages",
}

ONNXRUNTIME_SUBMODULE_SOURCES = (
    {
        "id": "onnxruntime-submodule-onnx-e709452ef2bb",
        "name": "ONNX",
        "version": "e709452ef2bbc1d113faf678c24e6d3467696e83",
        "filename": "onnx-e709452ef2bbc1d113faf678c24e6d3467696e83.tar.gz",
        "url": "https://codeload.github.com/onnx/onnx/tar.gz/e709452ef2bbc1d113faf678c24e6d3467696e83",
        "sha256": "3001af7fb316cefd02c3b586139167d43eb3cf79b78aed47645831593dfbd015",
        "source_of_truth": "https://github.com/onnx/onnx/commit/e709452ef2bbc1d113faf678c24e6d3467696e83",
        "license": "Apache-2.0",
        "license_paths": ["onnx-e709452ef2bbc1d113faf678c24e6d3467696e83/LICENSE"],
        "build_role": "ONNX Runtime CPU external submodule",
    },
    {
        "id": "onnxruntime-submodule-libprotobuf-mutator-7a2ed51a6b68",
        "name": "libprotobuf-mutator",
        "version": "7a2ed51a6b682a83e345ff49fc4cfd7ca47550db",
        "filename": "libprotobuf-mutator-7a2ed51a6b682a83e345ff49fc4cfd7ca47550db.tar.gz",
        "url": "https://codeload.github.com/google/libprotobuf-mutator/tar.gz/7a2ed51a6b682a83e345ff49fc4cfd7ca47550db",
        "sha256": "d51365191580c4bf5e9ff104eebcfe34f7ff5f471006d7a460c15dcb3657501c",
        "source_of_truth": "https://github.com/google/libprotobuf-mutator/commit/7a2ed51a6b682a83e345ff49fc4cfd7ca47550db",
        "license": "Apache-2.0",
        "license_paths": ["libprotobuf-mutator-7a2ed51a6b682a83e345ff49fc4cfd7ca47550db/LICENSE"],
        "build_role": "optional ONNX Runtime fuzz/test submodule retained for a complete pinned source graph",
    },
    {
        "id": "onnxruntime-submodule-emsdk-419021fa0404",
        "name": "Emscripten SDK",
        "version": "419021fa040428bc69ef1559b325addb8e10211f",
        "filename": "emsdk-419021fa040428bc69ef1559b325addb8e10211f.tar.gz",
        "url": "https://codeload.github.com/emscripten-core/emsdk/tar.gz/419021fa040428bc69ef1559b325addb8e10211f",
        "sha256": "26c3ef13fc8285a209fde5ac3e6eec17e2a24e59d6af76f92f54e6bf62998a72",
        "source_of_truth": "https://github.com/emscripten-core/emsdk/commit/419021fa040428bc69ef1559b325addb8e10211f",
        "license": "MIT",
        "license_paths": ["emsdk-419021fa040428bc69ef1559b325addb8e10211f/LICENSE"],
        "build_role": "optional ONNX Runtime web submodule retained from the pinned repository graph",
    },
)

# CPU CMake's FetchContent graph from ONNX Runtime cmake/deps.txt and
# onnxruntime_external_deps.cmake.  GPU, WebGPU, training, and benchmark-only
# inputs are deliberately excluded; the release uses the x64 CPU provider.
ONNXRUNTIME_CPU_SOURCES = (
    {
        "id": "onnxruntime-dependency-abseil-20250512.0",
        "name": "abseil-cpp",
        "version": "20250512.0",
        "filename": "abseil-cpp-20250512.0.zip",
        "url": "https://github.com/abseil/abseil-cpp/archive/refs/tags/20250512.0.zip",
        "sha256": "520551a68a57f58be691151d59918a7ddcd8d727f81c0bb530bca272f985e674",
        "source_of_truth": "https://github.com/abseil/abseil-cpp/releases/tag/20250512.0",
        "license": "Apache-2.0",
        "license_paths": ["abseil-cpp-20250512.0/LICENSE"],
        "upstream_sha1": "3d6ff7e7ce144d9a53a53bef1f1bf79e1da4b8e1",
        "build_role": "ONNX Runtime CPU dependency",
    },
    {
        "id": "onnxruntime-dependency-date-3.0.1",
        "name": "date",
        "version": "3.0.1",
        "filename": "date-3.0.1.zip",
        "url": "https://github.com/HowardHinnant/date/archive/refs/tags/v3.0.1.zip",
        "sha256": "f4300b96f7a304d4ef9bf6e0fa3ded72159f7f2d0f605bdde3e030a0dba7cf9f",
        "source_of_truth": "https://github.com/HowardHinnant/date/releases/tag/v3.0.1",
        "license": "MIT",
        "license_paths": ["date-3.0.1/LICENSE.txt"],
        "upstream_sha1": "2dac0c81dc54ebdd8f8d073a75c053b04b56e159",
        "build_role": "ONNX Runtime CPU dependency",
    },
    {
        "id": "onnxruntime-dependency-eigen-1d8b82b07408",
        "name": "Eigen",
        "version": "1d8b82b0740839c0de7f1242a3585e3390ff5f33",
        "filename": "eigen-1d8b82b0740839c0de7f1242a3585e3390ff5f33.zip",
        "url": "https://github.com/eigen-mirror/eigen/archive/1d8b82b0740839c0de7f1242a3585e3390ff5f33/eigen-1d8b82b0740839c0de7f1242a3585e3390ff5f33.zip",
        "sha256": "6a60d76351f97132669daeeb721d6bf14b008101883ad2d687a3201c5c461eb0",
        "source_of_truth": "https://github.com/eigen-mirror/eigen/commit/1d8b82b0740839c0de7f1242a3585e3390ff5f33",
        "license": "MPL-2.0",
        "license_paths": [
            "eigen-1d8b82b0740839c0de7f1242a3585e3390ff5f33/LICENSE",
            "eigen-1d8b82b0740839c0de7f1242a3585e3390ff5f33/COPYING.APACHE",
            "eigen-1d8b82b0740839c0de7f1242a3585e3390ff5f33/COPYING.BSD",
            "eigen-1d8b82b0740839c0de7f1242a3585e3390ff5f33/COPYING.MINPACK",
            "eigen-1d8b82b0740839c0de7f1242a3585e3390ff5f33/COPYING.MPL2",
            "eigen-1d8b82b0740839c0de7f1242a3585e3390ff5f33/COPYING.README",
        ],
        "upstream_sha1": "05b19b49e6fbb91246be711d801160528c135e34",
        "build_role": "ONNX Runtime CPU dependency",
    },
    {
        "id": "onnxruntime-dependency-flatbuffers-23.5.26",
        "name": "flatbuffers",
        "version": "23.5.26",
        "filename": "flatbuffers-23.5.26.zip",
        "url": "https://github.com/google/flatbuffers/archive/refs/tags/v23.5.26.zip",
        "sha256": "57bd580c0772fd1a726c34ab8bf05325293bc5f9c165060a898afa1feeeb95e1",
        "source_of_truth": "https://github.com/google/flatbuffers/releases/tag/v23.5.26",
        "license": "Apache-2.0",
        "license_paths": ["flatbuffers-23.5.26/LICENSE"],
        "upstream_sha1": "59422c3b5e573dd192fead2834d25951f1c1670c",
        "build_role": "ONNX Runtime CPU dependency",
    },
    {
        "id": "onnxruntime-dependency-json-3.11.3",
        "name": "nlohmann-json",
        "version": "3.11.3",
        "filename": "json-3.11.3.zip",
        "url": "https://github.com/nlohmann/json/archive/refs/tags/v3.11.3.zip",
        "sha256": "04022b05d806eb5ff73023c280b68697d12b93e1b7267a0b22a1a39ec7578069",
        "source_of_truth": "https://github.com/nlohmann/json/releases/tag/v3.11.3",
        "license": "MIT",
        "license_paths": ["json-3.11.3/LICENSE.MIT"],
        "upstream_sha1": "5e88795165cc8590138d1f47ce94ee567b85b4d6",
        "build_role": "ONNX Runtime CPU dependency",
    },
    {
        "id": "onnxruntime-dependency-gsl-4.0.0",
        "name": "microsoft-gsl",
        "version": "4.0.0",
        "filename": "GSL-4.0.0.zip",
        "url": "https://github.com/microsoft/GSL/archive/refs/tags/v4.0.0.zip",
        "sha256": "eb91fcb10a6aa5ccb1d224e07a56c8ecffe9a1bb601fa1848276ec46a2200bfb",
        "source_of_truth": "https://github.com/microsoft/GSL/releases/tag/v4.0.0",
        "license": "MIT",
        "license_paths": ["GSL-4.0.0/LICENSE"],
        "upstream_sha1": "cf368104cd22a87b4dd0c80228919bb2df3e2a14",
        "build_role": "ONNX Runtime CPU dependency",
    },
    {
        "id": "onnxruntime-dependency-wil-1.0.230629.1",
        "name": "microsoft-wil",
        "version": "1.0.230629.1",
        "filename": "wil-1.0.230629.1.zip",
        "url": "https://github.com/microsoft/wil/archive/refs/tags/v1.0.230629.1.zip",
        "sha256": "f116af6cd96b8404d5e3cd6ef18853f7baa9c7d96930e741591fea8b5a3ef919",
        "source_of_truth": "https://github.com/microsoft/wil/releases/tag/v1.0.230629.1",
        "license": "MIT",
        "license_paths": ["wil-1.0.230629.1/LICENSE"],
        "upstream_sha1": "e4a542a323c070376f7c2d1973d0f7ddbc1d2fa5",
        "build_role": "ONNX Runtime CPU dependency",
    },
    {
        "id": "onnxruntime-dependency-mp11-boost-1.82.0",
        "name": "Boost.MP11",
        "version": "1.82.0",
        "filename": "mp11-boost-1.82.0.zip",
        "url": "https://github.com/boostorg/mp11/archive/refs/tags/boost-1.82.0.zip",
        "sha256": "81431bdc44c439a324e02c07ed067f8f556419fd86f2d8b486ff568df6aac899",
        "source_of_truth": "https://github.com/boostorg/mp11/releases/tag/boost-1.82.0",
        "license": "BSL-1.0",
        "upstream_sha1": "9bc9e01dffb64d9e0773b2e44d2f22c51aace063",
        "build_role": "ONNX Runtime CPU dependency",
    },
    {
        "id": "onnxruntime-dependency-onnx-1.18.0",
        "name": "ONNX",
        "version": "1.18.0",
        "filename": "onnx-1.18.0.zip",
        "url": "https://github.com/onnx/onnx/archive/refs/tags/v1.18.0.zip",
        "sha256": "23b6f113b05ac7aa7fac0128df69aca2eabd8c8f92d2ebe39fa741a47addec6f",
        "source_of_truth": "https://github.com/onnx/onnx/releases/tag/v1.18.0",
        "license": "Apache-2.0",
        "license_paths": ["onnx-1.18.0/LICENSE"],
        "upstream_sha1": "f156d032a3af91b66d554e11158b33ca77bbb1f2",
        "build_role": "ONNX Runtime CPU dependency",
    },
    {
        "id": "onnxruntime-dependency-protobuf-21.12",
        "name": "protobuf",
        "version": "21.12",
        "filename": "protobuf-21.12.zip",
        "url": "https://github.com/protocolbuffers/protobuf/archive/refs/tags/v21.12.zip",
        "sha256": "6a31b662deaeb0ac35e6287bda2f3369b19836e6c9f8828d4da444346f420298",
        "source_of_truth": "https://github.com/protocolbuffers/protobuf/releases/tag/v21.12",
        "license": "BSD-3-Clause",
        "license_paths": [
            "protobuf-21.12/LICENSE",
            "protobuf-21.12/third_party/utf8_range/LICENSE",
        ],
        "upstream_sha1": "7cf2733949036c7d52fda017badcab093fe73bfa",
        "build_role": "ONNX Runtime CPU dependency and protoc build source",
    },
    {
        "id": "onnxruntime-dependency-cpuinfo-8a1772",
        "name": "cpuinfo",
        "version": "8a1772a0c5c447df2d18edf33ec4603a8c9c04a6",
        "filename": "cpuinfo-8a1772a0c5c447df2d18edf33ec4603a8c9c04a6.zip",
        "url": "https://github.com/pytorch/cpuinfo/archive/8a1772a0c5c447df2d18edf33ec4603a8c9c04a6.zip",
        "sha256": "4bf314b3f04db2fd984fef38a7e278e702b74297ef0af592b73296edba02b9d4",
        "source_of_truth": "https://github.com/pytorch/cpuinfo/commit/8a1772a0c5c447df2d18edf33ec4603a8c9c04a6",
        "license": "BSD-2-Clause",
        "license_paths": [
            "cpuinfo-8a1772a0c5c447df2d18edf33ec4603a8c9c04a6/LICENSE",
            "cpuinfo-8a1772a0c5c447df2d18edf33ec4603a8c9c04a6/deps/clog/LICENSE",
        ],
        "upstream_sha1": "85bf8a60dae026b99b6ccd78606c85ed83bfb2cd",
        "build_role": "ONNX Runtime CPU dependency",
    },
    {
        "id": "onnxruntime-dependency-re2-2024-07-02",
        "name": "re2",
        "version": "2024-07-02",
        "filename": "re2-2024-07-02.zip",
        "url": "https://github.com/google/re2/archive/refs/tags/2024-07-02.zip",
        "sha256": "a835fe55fbdcd8e80f38584ab22d0840662c67f2feb36bd679402da9641dc71e",
        "source_of_truth": "https://github.com/google/re2/releases/tag/2024-07-02",
        "license": "BSD-3-Clause",
        "license_paths": ["re2-2024-07-02/LICENSE"],
        "upstream_sha1": "646e1728269cde7fcef990bf4a8e87b047882e88",
        "build_role": "ONNX Runtime CPU dependency",
    },
    {
        "id": "onnxruntime-dependency-safeint-3.0.28",
        "name": "SafeInt",
        "version": "3.0.28",
        "filename": "SafeInt-3.0.28.zip",
        "url": "https://github.com/dcleblanc/SafeInt/archive/refs/tags/3.0.28.zip",
        "sha256": "3ffbd9a2fdff45da77da3e7269e9aa512ea43bed5c38ce8fd8f3d1068a032c3f",
        "source_of_truth": "https://github.com/dcleblanc/SafeInt/releases/tag/3.0.28",
        "license": "MIT",
        "license_paths": [
            "SafeInt-3.0.28/LICENSE",
            "SafeInt-3.0.28/Archive/license/license.json",
        ],
        "upstream_sha1": "23f252040ff6cb9f1fd18575b32fa8fb5928daac",
        "build_role": "ONNX Runtime CPU dependency",
    },
)

OPENBLAS_SOURCES = (
    {
        "id": "openblas-upstream-9bdf051b",
        "name": "OpenBLAS upstream (NumPy ILP64)",
        "version": "9bdf051b96e956f848dfcef89c23e1993b0e1b3e",
        "filename": "OpenBLAS-9bdf051b96e956f848dfcef89c23e1993b0e1b3e.tar.gz",
        "url": "https://github.com/OpenMathLib/OpenBLAS/archive/9bdf051b96e956f848dfcef89c23e1993b0e1b3e.tar.gz",
        "sha256": "c2cb4ccf65724f363b58bc96e9b68f661a56ea6da048fdb5dbe65997f48d2ac4",
        "source_of_truth": "https://github.com/OpenMathLib/OpenBLAS/commit/9bdf051b96e956f848dfcef89c23e1993b0e1b3e",
        "build_role": "OpenBLAS source used by NumPy 2.5.1's scipy-openblas64 build",
        "license_paths": ["OpenBLAS-9bdf051b96e956f848dfcef89c23e1993b0e1b3e/LICENSE"],
    },
    {
        "id": "openblas-recipe-numpy-0.3.33.112.0",
        "name": "NumPy OpenBLAS build recipe",
        "version": "0.3.33.112.0",
        "filename": "openblas-libs-0.3.33.112.0.tar.gz",
        "url": "https://github.com/MacPython/openblas-libs/archive/refs/tags/v0.3.33.112.0.tar.gz",
        "sha256": "557f08e84c0ea58c5020453c101ba5c8dea71ce923650a9d57d9c49e3d844e8c",
        "source_of_truth": "https://github.com/MacPython/openblas-libs/tree/v0.3.33.112.0",
        "build_role": "exact NumPy 2.5.1 Windows and Linux OpenBLAS source and patch recipe",
        "license_paths": ["openblas-libs-0.3.33.112.0/LICENSE.txt"],
    },
)

# NumPy's Linux wheel ships the GCC 8.5.0 Fortran and quad-math runtimes of the
# manylinux_2_28 (AlmaLinux 8) image that built scipy-openblas. Their machine
# code matches every AlmaLinux 8.10 build of them; this is the build the
# OpenBLAS objects name.
GCC_RUNTIME_SOURCE = {
    "id": "gcc-runtime-8.5.0-28.el8_10.alma.1",
    "name": "GCC (libgfortran and libquadmath runtimes)",
    "version": "8.5.0-28.el8_10.alma.1",
    "filename": "gcc-8.5.0-28.el8_10.alma.1.src.rpm",
    "url": "https://repo.almalinux.org/vault/8.10/BaseOS/Source/Packages/gcc-8.5.0-28.el8_10.alma.1.src.rpm",
    "sha256": "c94dbbd2cd6d5d01a5a6822ea18f8ce34942c25a80e17b4682d547d5e652dbd0",
    "source_of_truth": "https://repo.almalinux.org/vault/8.10/BaseOS/Source/Packages/",
    "build_role": "source for the libgfortran and libquadmath copies in NumPy's Linux wheel",
    "license": "GPL-3.0-or-later WITH GCC-exception-3.1; LGPL-2.1-or-later (libquadmath)",
}

# The Linux AppImage embeds the pinned AppImage type2-runtime (release-package.yml
# APPIMAGE_RUNTIME_URL), a static-pie executable that links libfuse3, squashfuse,
# zstd, zlib, mimalloc and musl. Its tag's scripts/docker/Dockerfile builds it on
# Alpine 3.21: libfuse and squashfuse come from the pinned archives in
# scripts/common/install-dependencies.sh, the rest from Alpine packages. The
# Alpine versions are those of the aports 3.21-stable branch while the tag's
# release assets were built (musl-dev 1.2.5-r9, zlib 1.3.1-r2, zstd 1.5.6-r2,
# mimalloc2 2.1.7-r0; none changed between 2025-11-06 and 2025-12-08). Alpine's
# zlib, zstd and mimalloc2 packages build the upstream archives below unpatched
# (mimalloc2 only adds a CMake suffix patch); musl-dev adds four patches that
# reach x86_64 code, pinned at the last commit that changed main/musl.
APPIMAGE_RUNTIME_SOURCE = {
    "id": "appimage-runtime-type2-runtime-20251108",
    "name": "AppImage type2-runtime",
    "version": "20251108",
    "filename": "type2-runtime-20251108.tar.gz",
    "url": "https://github.com/AppImage/type2-runtime/archive/refs/tags/20251108.tar.gz",
    "sha256": "4c4f6df4647c9f01f871d7edd3716d8aeeffda9d22ffbebe3fccd95a6ab52c95",
    "source_of_truth": "https://github.com/AppImage/type2-runtime/tree/20251108",
    "build_role": (
        "source and build recipe for the AppImage runtime the Linux AppImage embeds, "
        "including scripts/docker/Dockerfile and patches/libfuse/mount.c.diff"
    ),
    "license": "MIT",
    "license_paths": ["type2-runtime-20251108/LICENSE"],
}
# GitHub's mirror of aports: Alpine's own GitLab answers CI runners with HTTP 418.
_ALPINE_MUSL = "https://raw.githubusercontent.com/alpinelinux/aports/efd4d5df7be0ea48d98512671f676fc5ceb14899/main/musl/"
APPIMAGE_RUNTIME_SOURCES = (
    APPIMAGE_RUNTIME_SOURCE,
    {
        "id": "appimage-runtime-libfuse-3.15.0",
        "name": "libfuse",
        "version": "3.15.0",
        "filename": "fuse-3.15.0.tar.xz",
        "url": "https://github.com/libfuse/libfuse/releases/download/fuse-3.15.0/fuse-3.15.0.tar.xz",
        "sha256": "70589cfd5e1cff7ccd6ac91c86c01be340b227285c5e200baa284e401eea2ca0",
        "source_of_truth": "https://github.com/libfuse/libfuse/releases/tag/fuse-3.15.0",
        "build_role": "libfuse3 static library linked into the AppImage runtime, built with the type2-runtime mount.c patch",
        "license": "LGPL-2.1-only (lib/ and include/)",
        "license_paths": ["fuse-3.15.0/LICENSE", "fuse-3.15.0/LGPL2.txt"],
    },
    {
        "id": "appimage-runtime-squashfuse-0.5.2",
        "name": "squashfuse",
        "version": "0.5.2",
        "filename": "squashfuse-0.5.2.tar.gz",
        "url": "https://github.com/vasi/squashfuse/archive/0.5.2.tar.gz",
        "sha256": "db0238c5981dabbd80ee09ae15387f390091668ca060a7bc38047912491443d3",
        "source_of_truth": "https://github.com/vasi/squashfuse/tree/0.5.2",
        "build_role": "squashfuse and squashfuse_ll static libraries linked into the AppImage runtime",
        "license": "BSD-2-Clause",
        "license_paths": ["squashfuse-0.5.2/LICENSE"],
    },
    {
        "id": "appimage-runtime-zstd-1.5.6",
        "name": "zstd",
        "version": "1.5.6",
        "filename": "zstd-1.5.6.tar.gz",
        "url": "https://github.com/facebook/zstd/releases/download/v1.5.6/zstd-1.5.6.tar.gz",
        "sha256": "8c29e06cf42aacc1eafc4077ae2ec6c6fcb96a626157e0593d5e82a34fd403c1",
        "source_of_truth": "https://github.com/facebook/zstd/releases/tag/v1.5.6",
        "build_role": "libzstd static library linked into the AppImage runtime (Alpine zstd-static 1.5.6-r2)",
        "license": "BSD-3-Clause OR GPL-2.0-only",
        "license_paths": ["zstd-1.5.6/LICENSE", "zstd-1.5.6/COPYING"],
    },
    {
        "id": "appimage-runtime-zlib-1.3.1",
        "name": "zlib",
        "version": "1.3.1",
        "filename": "zlib-1.3.1.tar.gz",
        "url": "https://github.com/madler/zlib/releases/download/v1.3.1/zlib-1.3.1.tar.gz",
        "sha256": "9a93b2b7dfdac77ceba5a558a580e74667dd6fede4585b91eefb60f03b72df23",
        "source_of_truth": "https://github.com/madler/zlib/releases/tag/v1.3.1",
        "build_role": "zlib static library linked into the AppImage runtime (Alpine zlib-static 1.3.1-r2)",
        "license": "Zlib",
        "license_paths": ["zlib-1.3.1/LICENSE"],
    },
    {
        "id": "appimage-runtime-mimalloc-2.1.7",
        "name": "mimalloc",
        "version": "2.1.7",
        "filename": "mimalloc-2.1.7.tar.gz",
        "url": "https://github.com/microsoft/mimalloc/archive/refs/tags/v2.1.7.tar.gz",
        "sha256": "0eed39319f139afde8515010ff59baf24de9e47ea316a315398e8027d198202d",
        "source_of_truth": "https://github.com/microsoft/mimalloc/releases/tag/v2.1.7",
        "build_role": "mimalloc static library linked into the AppImage runtime (Alpine mimalloc2-dev 2.1.7-r0, secure build)",
        "license": "MIT",
        "license_paths": ["mimalloc-2.1.7/LICENSE"],
    },
    {
        "id": "appimage-runtime-musl-1.2.5",
        "name": "musl libc",
        "version": "1.2.5",
        "filename": "musl-1.2.5.tar.gz",
        "url": "https://musl.libc.org/releases/musl-1.2.5.tar.gz",
        "sha256": "a9a118bbe84d8764da0ea0d28b3ab3fae8477fc7e4085d90102b8596fc7c75e4",
        "source_of_truth": "https://musl.libc.org/releases/",
        "build_role": "musl libc static library linked into the AppImage runtime (Alpine musl-dev 1.2.5-r9, with the patches below)",
        "license": "MIT; portions under other permissive licenses listed in COPYRIGHT",
        "license_paths": ["musl-1.2.5/COPYRIGHT"],
    },
    *(
        {
            "id": f"appimage-runtime-musl-patch-{short}",
            "name": f"musl libc Alpine patch: {short}",
            "version": "1.2.5-r9",
            "filename": filename,
            "url": _ALPINE_MUSL + filename,
            "sha256": sha256,
            "source_of_truth": "https://github.com/alpinelinux/aports/blob/efd4d5df7be0ea48d98512671f676fc5ceb14899/main/musl/APKBUILD",
            "build_role": "Alpine 3.21 patch applied to the musl libc linked into the AppImage runtime",
            "license": "MIT",
        }
        for short, filename, sha256 in (
            (
                "handle-aux-at_base",
                "handle-aux-at_base.patch",
                "2a65e03b94217063d72fe998e5fb2e25cd01716078a3ba1b0ab574ab205111e6",
            ),
            (
                "isatty-glibc-align",
                "isatty-glibc-align.patch",
                "1321d542b40921a4c248bb2d15dbd03fcbbf008c8725eb2043d3cab62faeba48",
            ),
            (
                "ldso-early-page-size",
                "ldso-fix-non-functional-fix-to-early-dynamic-PAGE_SI.patch",
                "7f5806124d4a89536e53a07bfe95fcd0a8f1b7a27fc0dfc89c78c724dea1c924",
            ),
            (
                "CVE-2025-26519",
                "CVE-2025-26519.patch",
                "ab382da2bb5e1cc32d8904be28fb13f8ad3ce813967bd4bf7f5b1c6baee33e17",
            ),
        )
    ),
)

MESA_SOURCE = {
    "name": "Mesa llvmpipe",
    "version": "11.2.2",
    "filename": "mesa-11.2.2.tar.xz",
    "url": "https://archive.mesa3d.org/older-versions/11.x/11.2.2/mesa-11.2.2.tar.xz",
    "sha256": "40e148812388ec7c6d7b6657d5a16e2e8dabba8b97ddfceea5197947647bdfb4",
    "source_of_truth": "https://wiki.qt.io/MesaLlvmpipe",
    "build_role": "source for Qt's bundled opengl32sw.dll Mesa software rasterizer",
    "license_paths": ["mesa-11.2.2/docs/COPYING"],
}

DEEPFILTER_RECIPE_FILES = (
    "build_deepfilter.ps1",
    "python/tools/build_deepfilter.py",
    "python/tools/bounded_download.py",
    "build-support/deepfilter/Cargo.toml",
    "build-support/deepfilter/Cargo.lock",
    "build-support/deepfilter/capi.rs",
    "build-support/deepfilter/provenance.json",
)


class SourceDistributionError(RuntimeError):
    """Raised when a source archive cannot be trusted or reproduced."""


def _validate_source_url(url: str) -> None:
    """Allow only HTTPS URLs on hosts whose content is pinned below."""
    try:
        parsed = urlparse(url)
        port = parsed.port
    except ValueError as exc:
        raise SourceDistributionError(f"Invalid source URL: {url!r}") from exc
    hostname = parsed.hostname.casefold() if parsed.hostname else ""
    if (
        parsed.scheme.casefold() != "https"
        or parsed.username
        or parsed.password
        or port is not None
        or hostname not in TRUSTED_SOURCE_HOSTS
    ):
        raise SourceDistributionError(
            f"Source URL must use trusted HTTPS: {url!r}"
        )


class _TrustedRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject an untrusted redirect before urllib opens the next hop."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        target = urljoin(req.full_url, newurl)
        _validate_source_url(target)
        return super().redirect_request(req, fp, code, msg, headers, target)


def _open_source_url(request: urllib.request.Request, *, timeout: int):
    """Open a pinned source URL while validating every redirect hop."""
    opener = urllib.request.build_opener(_TrustedRedirectHandler)
    return opener.open(request, timeout=timeout)


def _read_locked_versions(path: Path) -> dict[str, str]:
    """Read exact ``name==version`` pins from a pip-compile lock file."""
    versions: dict[str, str] = {}
    pattern = re.compile(r"^([A-Za-z0-9_.-]+)==([^\s;\\]+)")
    for line in path.read_text(encoding="utf-8").splitlines():
        match = pattern.match(line)
        if match:
            versions[match.group(1).casefold()] = match.group(2)
    return versions


def _read_locked_hashes(path: Path) -> dict[str, set[str]]:
    """Read all pip hash pins grouped by normalized package name."""
    hashes: dict[str, set[str]] = {}
    current: str | None = None
    package_pattern = re.compile(r"^([A-Za-z0-9_.-]+)==")
    hash_pattern = re.compile(r"--hash=sha256:([0-9a-fA-F]{64})")
    for line in path.read_text(encoding="utf-8").splitlines():
        match = package_pattern.match(line)
        if match:
            package_name = match.group(1).casefold()
            current = package_name
            hashes.setdefault(package_name, set())
        if current is not None:
            hashes[current].update(hash_pattern.findall(line))
    return hashes


def _fetch_json(url: str) -> dict[str, Any]:
    _validate_source_url(url)
    request = urllib.request.Request(url, headers={"User-Agent": "AudioForge source manifest"})
    try:
        with _open_source_url(request, timeout=60) as response:
            final_url = response.geturl() if hasattr(response, "geturl") else url
            if not isinstance(final_url, str):
                raise SourceDistributionError("Metadata redirect did not provide a URL")
            _validate_source_url(final_url)
            payload = json.load(response)
    except (OSError, ValueError) as exc:
        raise SourceDistributionError(f"Could not read metadata from {url}: {exc}") from exc
    if not isinstance(payload, dict):
        raise SourceDistributionError(f"Metadata at {url} was not an object")
    return payload


def _pypi_sdist(package: str, version: str) -> dict[str, str]:
    """Resolve the immutable PyPI sdist URL and digest for one pin."""
    metadata = _fetch_json(PYPI_JSON.format(name=package, version=version))
    files = metadata.get("urls")
    if not isinstance(files, list):
        raise SourceDistributionError(f"PyPI metadata for {package} {version} has no files")
    candidates = [
        item
        for item in files
        if isinstance(item, dict) and item.get("packagetype") == "sdist"
    ]
    if len(candidates) != 1:
        raise SourceDistributionError(
            f"Expected one sdist for {package} {version}, found {len(candidates)}"
        )
    item = candidates[0]
    filename = item.get("filename")
    url = item.get("url")
    digest = (item.get("digests") or {}).get("sha256")
    if not (
        isinstance(filename, str)
        and filename
        and isinstance(url, str)
        and url
        and isinstance(digest, str)
        and digest
    ):
        raise SourceDistributionError(f"PyPI metadata for {package} {version} is incomplete")
    return {"filename": filename, "url": url, "sha256": digest}


def _crate_entries() -> list[dict[str, Any]]:
    """Return exact registry source archives resolved for the Windows and Linux builds."""
    command = [
        "cargo",
        "metadata",
        "--locked",
        "--format-version",
        "1",
        "--filter-platform",
        "x86_64-pc-windows-msvc",
        "--filter-platform",
        "x86_64-unknown-linux-gnu",
        "--features",
        "extension-module",
    ]
    try:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        metadata = json.loads(completed.stdout)
        lock = tomllib.load((ROOT / "Cargo.lock").open("rb"))["package"]
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError, KeyError) as exc:
        raise SourceDistributionError(f"Could not resolve Cargo.lock sources: {exc}") from exc

    resolved_ids = {
        node["id"] for node in metadata.get("resolve", {}).get("nodes", [])
    }
    packages = [
        package
        for package in metadata.get("packages", [])
        if package.get("id") in resolved_ids and package.get("name") != "mic_eq_core"
    ]
    entries: list[dict[str, Any]] = []
    for package in sorted(packages, key=lambda item: (item["name"], item["version"])):
        matches = [
            item
            for item in lock
            if item.get("name") == package.get("name")
            and item.get("version") == package.get("version")
            and item.get("source") == package.get("source")
        ]
        if len(matches) != 1 or not matches[0].get("checksum"):
            raise SourceDistributionError(
                f"Cargo.lock checksum missing for {package.get('name')} {package.get('version')}"
            )
        name = str(package["name"])
        version = str(package["version"])
        entries.append(
            {
                "id": f"cargo-{name}-{version}",
                "kind": "cargo-crate",
                "name": name,
                "version": version,
                "filename": f"{name}-{version}.crate",
                "url": f"https://crates.io/api/v1/crates/{name}/{version}/download",
                "sha256": matches[0]["checksum"],
                "license": package.get("license"),
                "source_of_truth": f"https://crates.io/crates/{name}/{version}",
                "build_role": "resolved Rust dependency",
                "lock_file": "Cargo.lock",
            }
        )
    return entries


def _deepfilter_crate_entries() -> list[dict[str, Any]]:
    """Return registry archives in the pinned DeepFilter build lockfile."""
    lock_path = ROOT / "build-support" / "deepfilter" / "Cargo.lock"
    try:
        packages = tomllib.loads(lock_path.read_text(encoding="utf-8"))["package"]
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise SourceDistributionError(
            f"Could not read DeepFilter Cargo.lock sources: {exc}"
        ) from exc

    entries: list[dict[str, Any]] = []
    for package in sorted(packages, key=lambda item: (item.get("name", ""), item.get("version", ""))):
        source = package.get("source")
        checksum = package.get("checksum")
        if not (
            isinstance(source, str)
            and source.startswith("registry+")
            and isinstance(checksum, str)
            and checksum
        ):
            # The lock retains inactive optional git packages and the local
            # patched tract-linalg package.  The production metadata graph
            # does not resolve the former; the latter is represented below by
            # its immutable crate archive and checked-in patch recipe.
            continue
        name = str(package["name"])
        version = str(package["version"])
        entries.append(
            {
                "id": f"deepfilter-cargo-{name}-{version}",
                "kind": "cargo-crate",
                "name": name,
                "version": version,
                "filename": f"{name}-{version}.crate",
                "url": f"https://crates.io/api/v1/crates/{name}/{version}/download",
                "sha256": checksum,
                "source_of_truth": f"https://crates.io/crates/{name}/{version}",
                "build_role": "resolved DeepFilter C API dependency",
                "lock_file": "build-support/deepfilter/Cargo.lock",
            }
        )
    return entries


def _source_entry(
    *,
    identifier: str,
    kind: str,
    name: str,
    version: str,
    source: dict[str, Any],
    **extra: Any,
) -> dict[str, Any]:
    entry = {
        "id": identifier,
        "kind": kind,
        "name": name,
        "version": version,
        "filename": source["filename"],
        "url": source["url"],
        "sha256": source["sha256"],
        **extra,
    }
    if "license_paths" in source:
        entry["license_paths"] = source["license_paths"]
    return entry


def _runtime_assets(asset_file: Path) -> list[dict[str, Any]]:
    """The Windows and Linux runtime assets, each platform-neutral one once."""
    windows = load_asset_manifest(asset_file, platform="windows").assets
    linux = load_asset_manifest(asset_file, platform="linux").assets
    return [*windows, *(asset for asset in linux if asset.get("platform") == "linux")]


def _native_asset_entries() -> tuple[list[dict[str, Any]], list[str]]:
    """Describe non-source runtime assets without overstating source coverage."""
    asset_file = ROOT / "release-assets.json"
    if not asset_file.exists():
        return [], ["release-assets.json is missing"]
    try:
        assets = _runtime_assets(asset_file)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        return [], [f"Could not read release-assets.json: {exc}"]

    entries: list[dict[str, Any]] = []
    blockers: list[str] = []
    for asset in assets:
        path = str(asset.get("path", ""))
        origin = asset.get("origin")
        if not isinstance(origin, dict):
            origin = {}
        unresolved = origin.get("status") == "inherited-binary-build-identity-unresolved"
        license_text = str(asset.get("license") or "").casefold()
        restricted_license = "microsoft software license" in license_text or "proprietary" in license_text
        restricted = origin.get("status") in {
            "license-restricted",
            "proprietary",
            "distribution-blocked",
        } or asset.get("distribution_status") in {
            "license-restricted",
            "proprietary",
            "distribution-blocked",
        } or restricted_license
        source_url = asset.get("source")
        source_filename = (
            Path(urlparse(source_url).path).name
            if isinstance(source_url, str)
            else ""
        ) or Path(path).name or "asset"
        entry = {
            "id": f"runtime-{Path(path).name or 'asset'}",
            "kind": "runtime-asset",
            "name": path,
            "version": str(origin.get("version") or origin.get("commit") or "pinned"),
            "filename": source_filename,
            "url": source_url,
            # A package URL hashes the archive, while release-assets.json also
            # records each extracted file hash. Verify the bytes fetched from
            # the URL and keep the extracted identity separately.
            "sha256": (
                origin.get("archive_sha256")
                or origin.get("package_sha256")
                or asset.get("sha256")
            ),
            "asset_sha256": asset.get("sha256"),
            "status": "blocked" if unresolved or restricted else "available",
            "source_role": "runtime asset, not application source",
            "license": asset.get("license"),
        }
        if origin.get("status") == "verified-source-build":
            # The binary is a derived build output.  Its source inputs and
            # recipe are distributed separately and the build attestation
            # verifies the candidate output; do not put a workstation-specific
            # binary digest into the corresponding-source receipt.
            entry["source_build"] = True
        entries.append(entry)
        if unresolved:
            blockers.append(
                f"{path}: inherited binary build identity is unresolved; recover the exact source revision, compiler, and recipe"
            )
        if restricted:
            blockers.append(
                f"{path}: upstream distribution terms are not cleared for this binary; remove it or record an approved license"
            )
    return entries, blockers


def build_manifest() -> dict[str, Any]:
    """Resolve the current locked build into a deterministic source manifest."""
    runtime = _read_locked_versions(ROOT / "requirements" / "runtime.txt")
    dev = _read_locked_versions(ROOT / "requirements" / "dev.txt")
    required = {
        **{name.casefold(): runtime.get(name.casefold()) for name in PYSIDE_PACKAGES},
        "numpy": runtime.get("numpy"),
        "pywin32": runtime.get("pywin32"),
        "pyinstaller": dev.get("pyinstaller"),
    }
    missing = [name for name, version in required.items() if not version]
    if missing:
        raise SourceDistributionError(
            "Required pins are missing from the lock files: " + ", ".join(missing)
        )

    entries: list[dict[str, Any]] = _pyside_source_entries(runtime)
    for lock_name, display_name in PYPI_SDIST_PACKAGES:
        version = required.get(lock_name)
        if not isinstance(version, str):
            raise SourceDistributionError(f"Required pin is missing for {lock_name}")
        entries.append(
            _source_entry(
                identifier=f"python-{lock_name}-{version}",
                kind="python-sdist",
                name=display_name,
                version=version,
                source=_pypi_sdist(display_name, version),
                source_of_truth=f"https://pypi.org/project/{display_name}/{version}/#files",
                build_role="locked Python runtime or packaging tool",
            )
        )

    pywin32_version = required.get("pywin32")
    if not isinstance(pywin32_version, str):
        raise SourceDistributionError("Required pin is missing for pywin32")
    if pywin32_version != PYWIN32_SOURCE["version"]:
        raise SourceDistributionError(
            f"pywin32 {pywin32_version} has no verified source mapping; update PYWIN32_SOURCE"
        )
    entries.append(
        _source_entry(
            identifier=f"python-pywin32-{pywin32_version}",
            kind="python-source",
            name=PYWIN32_SOURCE["name"],
            version=pywin32_version,
            source=PYWIN32_SOURCE,
            source_of_truth=PYWIN32_SOURCE["source_of_truth"],
            build_role="locked Windows runtime dependency; PyPI publishes wheels only",
        )
    )

    qt_version = required["pyside6-essentials"]
    if not isinstance(qt_version, str):
        raise SourceDistributionError("Required pin is missing for pyside6-essentials")
    for module in QT_MODULE_SOURCES:
        module_name = str(module["module"])
        source: dict[str, Any] = {
            "filename": QT_SOURCE["filename_template"].format(module=module_name, version=qt_version),
            "url": QT_SOURCE["url_template"].format(
                module=module_name, minor=".".join(qt_version.split(".")[:2]), version=qt_version
            ),
            "sha256": str(module["sha256"]),
        }
        entries.append(
            _source_entry(
                identifier=f"qt-{module_name}-{qt_version}",
                kind="qt-source",
                name=str(module["description"]),
                version=qt_version,
                source=source,
                source_of_truth="https://download.qt.io/official_releases/qt/",
                build_role="corresponding source for the Qt libraries and plugins used by the Windows and Linux bundles",
                license="LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only",
            )
        )

    for source_spec in CPYTHON_EXTERNAL_SOURCES:
        name = str(source_spec["name"])
        version = str(source_spec["version"])
        source: dict[str, Any] = {
            "filename": f"cpython-source-deps-{name}-{version}.tar.gz",
            "url": f"https://github.com/python/cpython-source-deps/archive/refs/tags/{name}-{version}.tar.gz",
            "sha256": str(source_spec["sha256"]),
        }
        if "license_paths" in source_spec:
            source["license_paths"] = source_spec["license_paths"]
        extras: dict[str, Any] = {
            "source_of_truth": f"https://github.com/python/cpython-source-deps/tree/{name}-{version}",
            "build_role": f"source dependency used by CPython {EXPECTED_CPYTHON_VERSION} Windows build",
        }
        if source_spec.get("license"):
            extras["license"] = source_spec["license"]
        entries.append(
            _source_entry(
                identifier=f"cpython-external-{name}-{version}",
                kind="cpython-build-source",
                name=f"CPython external dependency: {name}",
                version=version,
                source=source,
                **extras,
            )
        )
    entries.extend(
        {
            **source,
            "kind": "native-build-source",
        }
        for source in (ONNXRUNTIME_SOURCE, *ONNXRUNTIME_SUBMODULE_SOURCES, *ONNXRUNTIME_CPU_SOURCES)
    )
    for source in OPENBLAS_SOURCES:
        entries.append(
            {
                **source,
                "kind": "native-build-source",
                "license": "BSD-3-Clause",
            }
        )
    entries.append({**GCC_RUNTIME_SOURCE, "kind": "native-build-source"})
    entries.extend({**source, "kind": "native-build-source"} for source in APPIMAGE_RUNTIME_SOURCES)
    entries.append(
        {
            **MESA_SOURCE,
            "id": "mesa-llvmpipe-11.2.2",
            "kind": "native-build-source",
            "license": "MIT",
        }
    )

    entries.extend(
        [
            {
                **DEEPFILTER_SOURCE,
                "id": f"deepfilter-upstream-{DEEPFILTER_SOURCE['version'][:12]}",
                "kind": "native-build-source",
                "license": "MIT",
                "build_role": "pinned DeepFilterNet source for the C API DLL recipe",
            },
            {
                **DEEPFILTER_TRACT_SOURCE,
                "id": "deepfilter-tract-linalg-0.21.17",
                "kind": "cargo-source-patch",
                "license": "MIT OR Apache-2.0",
                "build_role": "immutable input for the checked-in tract-linalg patch",
            },
        ]
    )

    entries.extend(_crate_entries())
    entries.extend(_deepfilter_crate_entries())
    runtime_entries, blockers = _native_asset_entries()
    entries.extend(runtime_entries)
    recipe_files, recipe_blockers = _recipe_files()
    blockers.extend(recipe_blockers)

    python_version = ".".join(str(part) for part in sys.version_info[:3])
    python_hash = PYTHON_SOURCE["sha256_by_version"].get(python_version)
    if python_version != EXPECTED_CPYTHON_VERSION:
        blockers.append(
            f"CPython {python_version}: release source manifest requires {EXPECTED_CPYTHON_VERSION}"
        )
    elif python_hash is None:
        blockers.append(f"CPython {python_version}: no verified source archive hash is recorded")
    else:
        entries.append(
            {
                "id": f"cpython-{python_version}",
                "kind": "cpython-source",
                "name": "CPython",
                "version": python_version,
                "filename": PYTHON_SOURCE["filename_template"].format(version=python_version),
                "url": PYTHON_SOURCE["url_template"].format(version=python_version),
                "sha256": python_hash,
                "source_of_truth": f"https://www.python.org/downloads/release/python-{python_version.replace('.', '')}/",
                "build_role": "locked interpreter used by the release workflow",
                "license": "PSF-2.0; Microsoft Distributable Code terms for Windows runtime",
                "license_paths": [
                    f"Python-{python_version}/LICENSE",
                    f"Python-{python_version}/PC/crtlicense.txt",
                ],
            }
        )

    entries.sort(key=lambda entry: str(entry["id"]).casefold())
    try:
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        project_version = project["project"]["version"]
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise SourceDistributionError(f"Could not read project version: {exc}") from exc

    return {
        "schema_version": 1,
        "project": "AudioForge",
        "project_version": project_version,
        "distribution_license": "MIT; bundled components retain their individual licenses",
        "original_source_license": "MIT",
        "status": "complete" if not blockers else "incomplete",
        "blockers": sorted(set(blockers)),
        "scope": (
            "Exact sources for the release Python runtime, PySide/Qt binding stack, "
            "PyInstaller bootloader, CPython, CPU ONNX Runtime graph, NumPy's Linux GCC runtimes, "
            "the Linux AppImage runtime and its statically linked libraries, "
            "and resolved Windows and Linux Cargo graphs. "
            "Runtime models and redistributable binaries are recorded separately."
        ),
        "recipes": [
            {
                "id": "deepfilter-build",
                "name": "DeepFilter C API build recipes for Windows and Linux",
                "files": recipe_files,
            }
        ],
        "entries": entries,
    }


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _read_project_version() -> str:
    try:
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        version = project["project"]["version"]
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise SourceDistributionError(f"Could not read project version: {exc}") from exc
    if not isinstance(version, str) or not version:
        raise SourceDistributionError("pyproject.toml has no project version")
    return version


def _cargo_lock_hashes(path: Path) -> dict[tuple[str, str], set[str]]:
    try:
        packages = tomllib.loads(path.read_text(encoding="utf-8"))["package"]
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise SourceDistributionError(f"Could not read Cargo lockfile {path}: {exc}") from exc
    hashes: dict[tuple[str, str], set[str]] = {}
    for package in packages:
        if not isinstance(package, dict) or not str(package.get("source", "")).startswith("registry+"):
            continue
        name = package.get("name")
        version = package.get("version")
        checksum = package.get("checksum")
        if (
            isinstance(name, str)
            and name
            and isinstance(version, str)
            and version
            and isinstance(checksum, str)
            and checksum
        ):
            hashes.setdefault((name.casefold(), version), set()).add(checksum)
    return hashes


def _recipe_files() -> tuple[list[dict[str, str]], list[str]]:
    """Hash the checked-in build recipe that is part of the project source."""
    files: list[dict[str, str]] = []
    blockers: list[str] = []
    for relative in DEEPFILTER_RECIPE_FILES:
        path = ROOT / relative
        if not path.is_file():
            blockers.append(f"DeepFilter recipe file is missing: {relative}")
            continue
        files.append({"path": relative, "sha256": _recipe_sha256(path)})
    return files, blockers


def _manifest_entry_ids(manifest: dict[str, Any], *, kind: str | None = None) -> set[str]:
    return {
        str(entry["id"])
        for entry in manifest.get("entries", [])
        if isinstance(entry, dict)
        and isinstance(entry.get("id"), str)
        and (kind is None or entry.get("kind") == kind)
    }


def _expected_runtime_entries() -> dict[str, dict[str, Any]]:
    """Read the current runtime asset identities without resolving networks."""
    asset_file = ROOT / "release-assets.json"
    try:
        assets = _runtime_assets(asset_file)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise SourceDistributionError(f"Could not read release-assets.json: {exc}") from exc
    expected: dict[str, dict[str, Any]] = {}
    for asset in assets:
        path = asset["path"]
        identifier = f"runtime-{Path(path).name or 'asset'}"
        if identifier in expected:
            raise SourceDistributionError(f"release-assets.json repeats asset identity {identifier}")
        expected[identifier] = asset
    return expected


def _pyside_source_entries(runtime: dict[str, str]) -> list[dict[str, Any]]:
    """Map the three wheels to their one verified upstream source archive."""
    for name in PYSIDE_PACKAGES:
        if runtime.get(name.casefold()) != PYSIDE_SOURCE["version"]:
            raise SourceDistributionError(
                f"{name} lock has no verified source mapping; update PYSIDE_SOURCE"
            )
    return [
        _source_entry(
            identifier=f"python-{name.casefold()}-{PYSIDE_SOURCE['version']}",
            kind="python-upstream-source",
            name=name,
            version=PYSIDE_SOURCE["version"],
            source=PYSIDE_SOURCE,
            source_of_truth=PYSIDE_SOURCE["source_of_truth"],
            license="LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only",
            build_role="Qt for Python runtime; PyPI publishes wheels only",
        )
        for name in PYSIDE_PACKAGES
    ]


def _expected_static_source_entries(runtime: dict[str, str]) -> dict[str, dict[str, str]]:
    """Return immutable source identities that do not require network metadata."""
    expected: dict[str, dict[str, str]] = {}
    for entry in _pyside_source_entries(runtime):
        expected[entry["id"]] = {
            key: str(entry[key]) for key in ("filename", "url", "sha256", "source_of_truth")
        }

    pywin32_version = runtime.get("pywin32")
    if pywin32_version == PYWIN32_SOURCE["version"]:
        expected[f"python-pywin32-{pywin32_version}"] = {
            key: str(PYWIN32_SOURCE[key])
            for key in ("filename", "url", "sha256", "source_of_truth")
        }

    qt_version = runtime.get("pyside6-essentials")
    if qt_version:
        minor = ".".join(qt_version.split(".")[:2])
        for module in QT_MODULE_SOURCES:
            module_name = str(module["module"])
            expected[f"qt-{module_name}-{qt_version}"] = {
                "filename": QT_SOURCE["filename_template"].format(module=module_name, version=qt_version),
                "url": QT_SOURCE["url_template"].format(
                    module=module_name, minor=minor, version=qt_version
                ),
                "sha256": str(module["sha256"]),
                "source_of_truth": "https://download.qt.io/official_releases/qt/",
            }

    for source_spec in CPYTHON_EXTERNAL_SOURCES:
        name = str(source_spec["name"])
        version = str(source_spec["version"])
        expected[f"cpython-external-{name}-{version}"] = {
            "filename": f"cpython-source-deps-{name}-{version}.tar.gz",
            "url": f"https://github.com/python/cpython-source-deps/archive/refs/tags/{name}-{version}.tar.gz",
            "sha256": str(source_spec["sha256"]),
            "source_of_truth": f"https://github.com/python/cpython-source-deps/tree/{name}-{version}",
        }

    static_sources = [
        ("mesa-llvmpipe-11.2.2", MESA_SOURCE),
        (str(GCC_RUNTIME_SOURCE["id"]), GCC_RUNTIME_SOURCE),
        *[(str(source["id"]), source) for source in APPIMAGE_RUNTIME_SOURCES],
        (f"deepfilter-upstream-{DEEPFILTER_SOURCE['version'][:12]}", DEEPFILTER_SOURCE),
        ("deepfilter-tract-linalg-0.21.17", DEEPFILTER_TRACT_SOURCE),
        *[(str(source["id"]), source) for source in OPENBLAS_SOURCES],
        (str(ONNXRUNTIME_SOURCE["id"]), ONNXRUNTIME_SOURCE),
        *[
            (str(source["id"]), source)
            for source in (*ONNXRUNTIME_SUBMODULE_SOURCES, *ONNXRUNTIME_CPU_SOURCES)
        ],
    ]
    for identifier, source in static_sources:
        expected[identifier] = {
            key: str(source[key])
            for key in ("filename", "url", "sha256", "source_of_truth")
        }
    return expected


def _validate_manifest(manifest: dict[str, Any], *, release: bool = False) -> None:
    """Reject malformed or untrusted manifests before touching the network."""
    if not isinstance(manifest, dict):
        raise SourceDistributionError("Source manifest is not an object")
    entries = manifest.get("entries")
    if not isinstance(entries, list) or not entries:
        raise SourceDistributionError("Source manifest must contain entries")
    blockers = manifest.get("blockers")
    if not isinstance(blockers, list) or not all(isinstance(item, str) and item for item in blockers):
        raise SourceDistributionError("Source manifest blockers must be nonempty strings")
    status = manifest.get("status")
    if status is not None and status not in {"complete", "incomplete"}:
        raise SourceDistributionError("Source manifest has an invalid status")
    if release and status not in {"complete", "incomplete"}:
        raise SourceDistributionError("Release source manifest must declare complete or incomplete status")
    if status == "complete" and blockers:
        raise SourceDistributionError("Complete source manifest cannot have blockers")
    if status == "incomplete" and not blockers:
        raise SourceDistributionError("Incomplete source manifest must have blockers")

    identifiers: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise SourceDistributionError("Source manifest contains a non-object entry")
        identifier = entry.get("id")
        if not isinstance(identifier, str) or not identifier or identifier in identifiers:
            raise SourceDistributionError(f"Source manifest has duplicate or invalid id: {identifier!r}")
        identifiers.add(identifier)
        for key in ("kind", "name", "version", "filename", "url", "sha256"):
            if not isinstance(entry.get(key), str) or not entry[key]:
                raise SourceDistributionError(f"Manifest entry {identifier!r} lacks {key}")
        _archive_target(Path("."), entry)
        if not re.fullmatch(r"[0-9a-fA-F]{64}", entry["sha256"]):
            raise SourceDistributionError(f"Manifest entry {identifier!r} has an invalid SHA-256")
        asset_sha256 = entry.get("asset_sha256")
        if asset_sha256 is not None and not re.fullmatch(r"[0-9a-fA-F]{64}", str(asset_sha256)):
            raise SourceDistributionError(f"Manifest entry {identifier!r} has an invalid asset SHA-256")
        entry_status = entry.get("status", "available")
        if entry_status not in {"available", "blocked"}:
            raise SourceDistributionError(f"Manifest entry {identifier!r} has an invalid status")
        license_paths = entry.get("license_paths")
        if license_paths is not None:
            if (
                not isinstance(license_paths, list)
                or not license_paths
                or any(
                    not isinstance(path, str)
                    or not path
                    or Path(path).is_absolute()
                    or ".." in Path(path).parts
                    for path in license_paths
                )
            ):
                raise SourceDistributionError(
                    f"Manifest entry {identifier!r} has unsafe license paths"
                )
        source_build = entry.get("source_build")
        if source_build is not None:
            if (
                entry.get("kind") != "runtime-asset"
                or not isinstance(source_build, bool)
            ):
                raise SourceDistributionError(
                    f"Manifest entry {identifier!r} has an invalid source-build marker"
                )
        if release and entry.get("kind") == "cargo-crate":
            lock_file = entry.get("lock_file")
            lock_paths = {
                "Cargo.lock": ROOT / "Cargo.lock",
                "build-support/deepfilter/Cargo.lock": ROOT
                / "build-support"
                / "deepfilter"
                / "Cargo.lock",
            }
            if lock_file not in lock_paths:
                raise SourceDistributionError(
                    f"Manifest entry {identifier!r} has no supported Cargo lock_file"
                )
            lock_hashes = _cargo_lock_hashes(lock_paths[lock_file])
            key = (entry["name"].casefold(), entry["version"])
            if entry["sha256"] not in lock_hashes.get(key, set()):
                raise SourceDistributionError(
                    f"Manifest entry {identifier!r} does not match {lock_file}"
                )
        _validate_source_url(entry["url"])
        source_of_truth = entry.get("source_of_truth")
        if source_of_truth is not None:
            if not isinstance(source_of_truth, str):
                raise SourceDistributionError(f"Manifest entry {identifier!r} has invalid source_of_truth")
            _validate_source_url(source_of_truth)

    if not release:
        return
    blocked_entries = [
        entry for entry in entries if entry.get("status", "available") == "blocked"
    ]
    if status == "complete" and blocked_entries:
        raise SourceDistributionError("Complete source manifest cannot contain blocked entries")
    if manifest.get("schema_version") != 1 or manifest.get("project") != "AudioForge":
        raise SourceDistributionError("Source manifest has an unsupported project or schema")
    project_version = manifest.get("project_version")
    if project_version != _read_project_version():
        raise SourceDistributionError(
            f"Source manifest project version {project_version!r} does not match pyproject.toml"
        )

    recipes = manifest.get("recipes")
    if not isinstance(recipes, list) or not recipes:
        raise SourceDistributionError("Release source manifest must record build recipe files")
    recipe_files: dict[str, str] = {}
    for recipe in recipes:
        if not isinstance(recipe, dict) or not isinstance(recipe.get("files"), list):
            raise SourceDistributionError("Source manifest has an invalid recipe record")
        for file_record in recipe["files"]:
            if not isinstance(file_record, dict):
                raise SourceDistributionError("Source manifest has an invalid recipe file record")
            relative = file_record.get("path")
            digest = file_record.get("sha256")
            if (
                not isinstance(relative, str)
                or not relative
                or Path(relative).is_absolute()
                or ".." in Path(relative).parts
                or not isinstance(digest, str)
                or not re.fullmatch(r"[0-9a-fA-F]{64}", digest)
            ):
                raise SourceDistributionError("Source manifest has an unsafe recipe file record")
            if relative in recipe_files:
                raise SourceDistributionError(f"Source manifest repeats recipe file {relative!r}")
            path = (ROOT / relative).resolve()
            try:
                path.relative_to(ROOT.resolve())
            except ValueError as exc:
                raise SourceDistributionError(f"Recipe file escapes the project: {relative!r}") from exc
            if not path.is_file():
                raise SourceDistributionError(f"Release recipe file is missing: {relative}")
            actual = _recipe_sha256(path)
            if actual.casefold() != digest.casefold():
                raise SourceDistributionError(f"Release recipe digest mismatch: {relative}")
            recipe_files[relative] = digest
    missing_recipe_files = set(DEEPFILTER_RECIPE_FILES) - set(recipe_files)
    if missing_recipe_files:
        if status == "complete" or not any(
            "DeepFilter recipe file is missing" in blocker for blocker in blockers
        ):
            raise SourceDistributionError(
                "Release source manifest omits recipe files: "
                + ", ".join(sorted(missing_recipe_files))
            )

    runtime = _read_locked_versions(ROOT / "requirements" / "runtime.txt")
    dev = _read_locked_versions(ROOT / "requirements" / "dev.txt")
    locked_hashes: dict[str, set[str]] = {}
    for lock_path in (ROOT / "requirements" / "runtime.txt", ROOT / "requirements" / "dev.txt"):
        for name, hashes in _read_locked_hashes(lock_path).items():
            locked_hashes.setdefault(name, set()).update(hashes)
    expected = {
        **{name: runtime.get(name.casefold()) for name in PYSIDE_PACKAGES},
        "NumPy": runtime.get("numpy"),
        "pywin32": runtime.get("pywin32"),
        "PyInstaller": dev.get("pyinstaller"),
    }
    for name, version in expected.items():
        matches = [
            entry.get("name", "").casefold() == name.casefold()
            and entry.get("version") == version
            for entry in entries
        ]
        if not isinstance(version, str) or not any(matches):
            raise SourceDistributionError(f"Manifest lacks locked source for {name} {version}")
        if name not in (*PYSIDE_PACKAGES, "pywin32") and not any(
            entry.get("sha256") in locked_hashes.get(name.casefold(), set())
            for entry in entries
            if entry.get("name", "").casefold() == name.casefold()
            and entry.get("version") == version
        ):
            raise SourceDistributionError(f"Manifest source hash for {name} {version} is not pinned in the lock")
    qt_version = runtime.get("pyside6-essentials")
    if not isinstance(qt_version, str) or not any(
        entry.get("kind") == "qt-source" and entry.get("version") == qt_version
        for entry in entries
    ):
        raise SourceDistributionError(f"Manifest lacks Qt source for {qt_version}")
    cpython_entries = [entry for entry in entries if entry.get("kind") == "cpython-source"]
    if len(cpython_entries) != 1 or cpython_entries[0].get("version") != EXPECTED_CPYTHON_VERSION:
        raise SourceDistributionError(
            f"Manifest must contain exactly CPython {EXPECTED_CPYTHON_VERSION} source"
        )
    expected_cpython_hash = PYTHON_SOURCE["sha256_by_version"].get(EXPECTED_CPYTHON_VERSION)
    if cpython_entries[0].get("sha256") != expected_cpython_hash:
        raise SourceDistributionError("Manifest CPython source hash is not the verified release archive")
    actual_python = ".".join(str(part) for part in sys.version_info[:3])
    if actual_python != EXPECTED_CPYTHON_VERSION:
        raise SourceDistributionError(
            f"Release source verification requires CPython {EXPECTED_CPYTHON_VERSION}, got {actual_python}"
        )
    pywin32_version = runtime.get("pywin32")
    if pywin32_version != PYWIN32_SOURCE["version"]:
        raise SourceDistributionError(
            f"pywin32 lock is {pywin32_version}; update the verified source mapping before release"
        )
    static_sources = _expected_static_source_entries(runtime)
    actual_by_id = {
        str(entry["id"]): entry
        for entry in entries
        if isinstance(entry, dict) and isinstance(entry.get("id"), str)
    }
    for identifier, expected_source in static_sources.items():
        actual = actual_by_id.get(identifier)
        if actual is None:
            raise SourceDistributionError(f"Manifest lacks current source identity for {identifier}")
        for key, expected_value in expected_source.items():
            if actual.get(key) != expected_value:
                raise SourceDistributionError(f"Manifest source identity is stale: {identifier} ({key})")

    expected_runtime = _expected_runtime_entries()
    actual_runtime = {
        str(entry["id"]): entry
        for entry in entries
        if entry.get("kind") == "runtime-asset"
    }
    if set(actual_runtime) != set(expected_runtime):
        raise SourceDistributionError("Manifest runtime assets are stale or incomplete")
    for identifier, expected_asset in expected_runtime.items():
        actual = actual_runtime[identifier]
        origin: dict[str, Any] = (
            expected_asset["origin"]
            if isinstance(expected_asset.get("origin"), dict)
            else {}
        )
        expected_sha = (
            origin.get("archive_sha256")
            or origin.get("package_sha256")
            or expected_asset.get("sha256")
        )
        expected_status = (
            "blocked"
            if origin.get("status") in {
                "inherited-binary-build-identity-unresolved",
                "license-restricted",
                "proprietary",
                "distribution-blocked",
            }
            or expected_asset.get("distribution_status")
            in {"license-restricted", "proprietary", "distribution-blocked"}
            or "microsoft software license" in str(expected_asset.get("license") or "").casefold()
            or "proprietary" in str(expected_asset.get("license") or "").casefold()
            else "available"
        )
        if actual.get("url") != expected_asset.get("source") or actual.get("sha256") != expected_sha:
            raise SourceDistributionError(f"Manifest runtime asset is stale: {identifier}")
        if actual.get("asset_sha256") != expected_asset.get("sha256"):
            raise SourceDistributionError(f"Manifest runtime asset digest is stale: {identifier}")
        if actual.get("status", "available") != expected_status:
            raise SourceDistributionError(f"Manifest runtime asset status is stale: {identifier}")
        expected_source_build = (
            isinstance(origin, dict) and origin.get("status") == "verified-source-build"
        )
        if actual.get("source_build", False) != expected_source_build:
            raise SourceDistributionError(f"Manifest runtime asset source-build marker is stale: {identifier}")

    expected_cargo_entries = _crate_entries() + _deepfilter_crate_entries()
    expected_cargo = {entry["id"] for entry in expected_cargo_entries}
    actual_cargo = {
        entry["id"] for entry in entries if entry.get("kind") == "cargo-crate"
    }
    if actual_cargo != expected_cargo:
        raise SourceDistributionError("Manifest Cargo graph is stale or incomplete")
    for expected_entry in expected_cargo_entries:
        actual = actual_by_id.get(str(expected_entry["id"]))
        if actual is None:
            raise SourceDistributionError(
                f"Manifest lacks current Cargo source identity for {expected_entry['id']}"
            )
        for key in ("filename", "url", "sha256", "lock_file"):
            if actual.get(key) != expected_entry.get(key):
                raise SourceDistributionError(
                    f"Manifest Cargo source identity is stale: {expected_entry['id']} ({key})"
                )

    required_ids = {
        *(f"qt-{module['module']}-{qt_version}" for module in QT_MODULE_SOURCES),
        *(
            f"cpython-external-{source['name']}-{source['version']}"
            for source in CPYTHON_EXTERNAL_SOURCES
        ),
        "mesa-llvmpipe-11.2.2",
        GCC_RUNTIME_SOURCE["id"],
        *(source["id"] for source in APPIMAGE_RUNTIME_SOURCES),
        f"deepfilter-upstream-{DEEPFILTER_SOURCE['version'][:12]}",
        "deepfilter-tract-linalg-0.21.17",
        *(source["id"] for source in OPENBLAS_SOURCES),
        ONNXRUNTIME_SOURCE["id"],
        *(source["id"] for source in ONNXRUNTIME_SUBMODULE_SOURCES),
        *(source["id"] for source in ONNXRUNTIME_CPU_SOURCES),
    }
    actual_ids = _manifest_entry_ids(manifest)
    missing_ids = required_ids - actual_ids
    if missing_ids:
        raise SourceDistributionError(
            "Manifest omits corresponding native sources: " + ", ".join(sorted(missing_ids))
        )


def load_manifest(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SourceDistributionError(f"Could not read source manifest {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise SourceDistributionError(f"Source manifest {path} has an invalid shape")
    _validate_manifest(value, release=True)
    return value


def _archive_target(root: Path, entry: dict[str, Any]) -> Path:
    filename = entry.get("filename")
    identifier = entry.get("id")
    digest = entry.get("sha256")
    if (
        not isinstance(filename, str)
        or not filename
        or not isinstance(identifier, str)
        or not identifier
        or not isinstance(digest, str)
        or not re.fullmatch(r"[0-9a-fA-F]{64}", digest)
    ):
        raise SourceDistributionError("Manifest entry has no safe id or filename")
    if Path(filename).name != filename or Path(identifier).name != identifier:
        raise SourceDistributionError(f"Unsafe source archive path in entry {identifier!r}")
    return root / "archives" / digest.lower()


def _is_derived_runtime_entry(entry: dict[str, Any]) -> bool:
    """Return whether an asset is verified by its source build attestation."""
    return entry.get("kind") == "runtime-asset" and entry.get("source_build") is True


def _recipe_sha256(path: Path) -> str:
    """Hash recipe text with checkout line endings normalized to LF."""
    data = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(data).hexdigest()


def _manifest_digest(manifest: dict[str, Any]) -> str:
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _git_archive_bytes(revision: str, version: str) -> bytes:
    resolved = _git_text("rev-parse", "--verify", f"{revision}^{{commit}}")
    short_revision = _git_text("rev-parse", "--short=12", resolved)
    prefix = f"AudioForge-{version}-{short_revision}/"
    try:
        completed = subprocess.run(
            ["git", "archive", "--format=tar", f"--prefix={prefix}", resolved],
            cwd=ROOT,
            check=True,
            capture_output=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SourceDistributionError(f"Could not recreate project source archive: {exc}") from exc
    return completed.stdout


def _tar_entries(data: bytes) -> list[tuple[str, str, int, str, str]]:
    """List what a tar extracts to, ignoring timestamps and owners."""
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as archive:
        entries = []
        for member in archive.getmembers():
            body = archive.extractfile(member) if member.isfile() else None
            digest = hashlib.sha256(body.read()).hexdigest() if body is not None else ""
            entries.append((member.name, member.type.decode(), member.mode, member.linkname, digest))
    return sorted(entries)


def _validate_project_archive(path: Path, manifest: dict[str, Any], revision: str) -> str:
    """Prove the project tar is the git archive for the recorded revision."""
    if not path.is_file():
        raise SourceDistributionError(f"Project source archive is missing: {path.name}")
    if not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise SourceDistributionError("Source receipt has an invalid resolved revision")
    actual_bytes = path.read_bytes()
    expected_bytes = _git_archive_bytes(revision, str(manifest["project_version"]))
    actual_digest = hashlib.sha256(actual_bytes).hexdigest()
    try:
        # Not a byte comparison: other git versions write different tar bytes.
        if _tar_entries(actual_bytes) != _tar_entries(expected_bytes):
            raise SourceDistributionError("Project source archive does not match the recorded git revision")
        with tarfile.open(fileobj=io.BytesIO(actual_bytes), mode="r:") as archive:
            members = archive.getmembers()
            if not members:
                raise SourceDistributionError("Project source archive is empty")
            prefix = f"AudioForge-{manifest['project_version']}-{revision[:12]}/"
            root_name = prefix.rstrip("/")
            names = [member.name for member in members]
            if any(
                (name == root_name and not member.isdir())
                or (name != root_name and not name.startswith(prefix))
                or Path(name).is_absolute()
                or ".." in Path(name).parts
                for member, name in zip(members, names, strict=True)
            ):
                raise SourceDistributionError("Project source archive contains an unsafe member")
            pyproject_name = prefix + "pyproject.toml"
            pyproject = archive.extractfile(pyproject_name)
            if pyproject is None:
                raise SourceDistributionError("Project source archive has no pyproject.toml")
            project = tomllib.loads(pyproject.read().decode("utf-8"))
            if project.get("project", {}).get("version") != manifest["project_version"]:
                raise SourceDistributionError("Project source archive version does not match the manifest")
    except (KeyError, OSError, tarfile.TarError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise SourceDistributionError(f"Could not inspect project source archive: {exc}") from exc
    return actual_digest


def _download(entry: dict[str, Any], destination: Path) -> Path:
    url = entry.get("url")
    expected = entry.get("sha256")
    if not isinstance(url, str) or not url or not isinstance(expected, str) or not expected:
        raise SourceDistributionError(f"Entry {entry.get('id')} is not a downloadable archive")
    _validate_source_url(url)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        actual = _sha256(destination)
        if actual == expected:
            return destination
        raise SourceDistributionError(
            f"Existing source archive hash mismatch for {entry.get('id')}: {actual} != {expected}"
        )

    temporary = destination.with_name(destination.name + f".{os.getpid()}.part")
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "AudioForge source distribution"})
        with _open_source_url(request, timeout=120) as response:
            final_url = response.geturl() if hasattr(response, "geturl") else url
            if not isinstance(final_url, str):
                raise SourceDistributionError(
                    f"Source URL redirect did not provide a URL for {entry.get('id')}"
                )
            _validate_source_url(final_url)
            with temporary.open("xb") as handle:
                digest = hashlib.sha256()
                size = 0
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    size += len(chunk)
                    if size > DOWNLOAD_MAX_BYTES:
                        raise SourceDistributionError(
                            f"Source download for {entry.get('id')} exceeded {DOWNLOAD_MAX_BYTES} bytes"
                        )
                    digest.update(chunk)
                    handle.write(chunk)
                handle.flush()
                os.fsync(handle.fileno())
        actual = digest.hexdigest()
        if actual != expected:
            raise SourceDistributionError(
                f"Downloaded source hash mismatch for {entry.get('id')}: {actual} != {expected}"
            )
        temporary.replace(destination)
        return destination
    except SourceDistributionError:
        temporary.unlink(missing_ok=True)
        raise
    except (OSError, ValueError) as exc:
        temporary.unlink(missing_ok=True)
        raise SourceDistributionError(
            f"Could not download source for {entry.get('id')}: {exc}"
        ) from exc
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def download_sources(
    manifest: dict[str, Any],
    destination: Path,
    *,
    include_runtime_assets: bool = False,
) -> list[Path]:
    """Download and verify all source entries, preserving blocked assets."""
    _validate_manifest(manifest)
    downloaded: list[Path] = []
    for entry in manifest["entries"]:
        if not isinstance(entry, dict):
            raise SourceDistributionError("Source manifest contains a non-object entry")
        if entry.get("kind") == "runtime-asset" and not include_runtime_assets:
            continue
        if _is_derived_runtime_entry(entry):
            continue
        if entry.get("status") == "blocked":
            continue
        target = _archive_target(destination, entry)
        downloaded.append(_download(entry, target))
    return downloaded


def verify_sources(
    manifest: dict[str, Any],
    destination: Path,
    *,
    allow_incomplete: bool = False,
    include_runtime_assets: bool = False,
    require_receipt: bool = False,
    revision: str | None = None,
) -> None:
    """Verify every downloaded source archive and enforce blocker visibility."""
    _validate_manifest(manifest)
    failures: list[str] = []
    expected_paths: set[Path] = set()
    for entry in manifest["entries"]:
        if not isinstance(entry, dict):
            raise SourceDistributionError("Source manifest contains a non-object entry")
        if entry.get("status") == "blocked":
            continue
        if entry.get("kind") == "runtime-asset" and not include_runtime_assets:
            continue
        if _is_derived_runtime_entry(entry):
            continue
        try:
            path = _archive_target(destination, entry)
            expected_paths.add(path.relative_to(destination))
            if not path.is_file():
                failures.append(f"missing {entry.get('id')}")
            elif _sha256(path) != entry.get("sha256"):
                failures.append(f"hash mismatch {entry.get('id')}")
        except SourceDistributionError as exc:
            failures.append(str(exc))
    archive_root = destination / "archives"
    if archive_root.is_dir():
        actual_paths = {
            path.relative_to(destination)
            for path in archive_root.rglob("*")
            if path.is_file()
        }
        for stale in sorted(actual_paths - expected_paths):
            failures.append(f"unexpected source archive {stale.as_posix()}")
    receipt_path = destination / "source-receipt.json"
    if require_receipt or receipt_path.exists():
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            failures.append(f"invalid source receipt: {exc}")
        else:
            if not isinstance(receipt, dict):
                failures.append("invalid source receipt: expected an object")
            else:
                if receipt.get("schema_version") != 1 or receipt.get("project") != manifest.get("project"):
                    failures.append("source receipt project or schema mismatch")
                if receipt.get("project_version") != manifest.get("project_version"):
                    failures.append("source receipt project version mismatch")
                if receipt.get("manifest_sha256") != _manifest_digest(manifest):
                    failures.append("source receipt manifest digest mismatch")
                receipt_revision = receipt.get("revision")
                if not isinstance(receipt_revision, str):
                    failures.append("source receipt revision is missing")
                else:
                    if revision is not None:
                        try:
                            resolved_revision = _git_text("rev-parse", "--verify", f"{revision}^{{commit}}")
                        except SourceDistributionError as exc:
                            failures.append(str(exc))
                        else:
                            if receipt_revision != resolved_revision:
                                failures.append("source receipt revision mismatch")
                    project_record = receipt.get("project_source")
                    if not isinstance(project_record, dict):
                        failures.append("source receipt project source record is missing")
                    elif project_record.get("path") != "AudioForge-project-source.tar":
                        failures.append("source receipt project source path is invalid")
                    else:
                        project_path = destination / "AudioForge-project-source.tar"
                        try:
                            project_digest = _validate_project_archive(
                                project_path, manifest, receipt_revision
                            )
                        except SourceDistributionError as exc:
                            failures.append(str(exc))
                        else:
                            if project_record.get("sha256") != project_digest:
                                failures.append("source receipt project source digest mismatch")
                            if project_record.get("bytes") != project_path.stat().st_size:
                                failures.append("source receipt project source size mismatch")
                records = receipt.get("archives")
                if not isinstance(records, list):
                    failures.append("source receipt archives are missing")
                else:
                    expected_records = []
                    for entry in manifest["entries"]:
                        if not isinstance(entry, dict):
                            continue
                        if entry.get("status") == "blocked":
                            continue
                        if entry.get("kind") == "runtime-asset" and not include_runtime_assets:
                            continue
                        if _is_derived_runtime_entry(entry):
                            continue
                        path = _archive_target(destination, entry)
                        expected_records.append(
                            {
                                "id": entry["id"],
                                "path": path.relative_to(destination).as_posix(),
                                "sha256": entry["sha256"],
                                "bytes": path.stat().st_size if path.is_file() else -1,
                            }
                        )
                    actual_records = sorted(
                        [record for record in records if isinstance(record, dict)],
                        key=lambda record: str(record.get("id")),
                    )
                    if actual_records != sorted(expected_records, key=lambda record: str(record["id"])):
                        failures.append("source receipt archives do not match the hydrated manifest")
    blockers = [str(item) for item in manifest.get("blockers", [])]
    if failures:
        raise SourceDistributionError("; ".join(failures))
    if blockers and not allow_incomplete:
        raise SourceDistributionError(
            "Corresponding-source manifest remains incomplete: " + "; ".join(blockers)
        )


def _git_text(*args: str) -> str:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SourceDistributionError(f"Could not inspect git revision: {exc}") from exc
    return completed.stdout.strip()


def _bundle_project_source(
    destination: Path,
    *,
    revision: str = "HEAD",
    expected_version: str | None = None,
) -> Path:
    """Archive a clean, version-matched project revision."""
    if _git_text("status", "--porcelain", "--untracked-files=all"):
        raise SourceDistributionError(
            "Refusing source bundle from a dirty worktree; commit the release first"
        )
    resolved = _git_text("rev-parse", "--verify", f"{revision}^{{commit}}")
    short_revision = _git_text("rev-parse", "--short=12", resolved)
    try:
        project = tomllib.loads(_git_text("show", f"{resolved}:pyproject.toml"))
        revision_version = project["project"]["version"]
    except (KeyError, TypeError, ValueError) as exc:
        raise SourceDistributionError(
            f"Release revision {resolved} has no readable project version"
        ) from exc
    if not isinstance(revision_version, str) or not revision_version:
        raise SourceDistributionError(f"Release revision {resolved} has no project version")
    expected_version = expected_version or _read_project_version()
    if revision_version != expected_version:
        raise SourceDistributionError(
            f"Revision {resolved} has version {revision_version}, expected {expected_version}"
        )
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / "AudioForge-project-source.tar"
    prefix = f"AudioForge-{revision_version}-{short_revision}/"
    command = ["git", "archive", "--format=tar", f"--prefix={prefix}", resolved]
    try:
        with output.open("wb") as handle:
            subprocess.run(command, cwd=ROOT, check=True, stdout=handle)
    except (OSError, subprocess.CalledProcessError) as exc:
        output.unlink(missing_ok=True)
        raise SourceDistributionError(f"Could not archive tracked project source: {exc}") from exc
    return output


def _write_receipt(
    destination: Path,
    manifest: dict[str, Any],
    *,
    revision: str,
    include_runtime_assets: bool,
) -> Path:
    """Record the exact hydrated inputs used by a source bundle."""
    resolved = _git_text("rev-parse", "--verify", f"{revision}^{{commit}}")
    archives: list[dict[str, Any]] = []
    for entry in manifest["entries"]:
        if not isinstance(entry, dict):
            continue
        if entry.get("status") == "blocked":
            continue
        if entry.get("kind") == "runtime-asset" and not include_runtime_assets:
            continue
        if _is_derived_runtime_entry(entry):
            continue
        path = _archive_target(destination, entry)
        archives.append(
            {
                "id": entry["id"],
                "path": path.relative_to(destination).as_posix(),
                "sha256": _sha256(path),
                "bytes": path.stat().st_size,
            }
        )
    receipt = {
        "schema_version": 1,
        "project": manifest["project"],
        "project_version": manifest["project_version"],
        "revision": resolved,
        "manifest_sha256": _manifest_digest(manifest),
        "project_source": {
            "path": "AudioForge-project-source.tar",
            "sha256": _sha256(destination / "AudioForge-project-source.tar"),
            "bytes": (destination / "AudioForge-project-source.tar").stat().st_size,
        },
        "archives": archives,
    }
    output = destination / "source-receipt.json"
    output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return output


def verify_archive_sidecars(
    archive: Path, checksum: Path, metadata_path: Path,
    manifest_path: Path, source_dir: Path, *, version: str, revision: str,
) -> None:
    """Bind the distributed source archive and extracted receipt to the candidate."""
    try:
        digest = _sha256(archive)
        if checksum.read_text(encoding="utf-8-sig").split() != [digest, archive.name]:
            raise SourceDistributionError("Corresponding-source checksum mismatch")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
        if not isinstance(metadata, dict):
            raise SourceDistributionError("Corresponding-source metadata must be an object")
        archived = metadata.get("archive")
        if not isinstance(archived, dict) or archived.get("name") != archive.name or archived.get("sha256") != digest:
            raise SourceDistributionError("Corresponding-source archive identity mismatch")
        expected = {
            "commit": _git_text("rev-parse", "--verify", f"{revision}^{{commit}}"),
            "version": version,
            "source_manifest_sha256": _sha256(manifest_path),
            "source_receipt_sha256": _sha256(source_dir / "source-receipt.json"),
            "project_source_sha256": _sha256(source_dir / "AudioForge-project-source.tar"),
            "project_source_name": "AudioForge-project-source.tar",
        }
        for key, value in expected.items():
            if metadata.get(key) != value:
                raise SourceDistributionError(f"Corresponding-source metadata mismatch: {key}")
    except (OSError, ValueError) as exc:
        raise SourceDistributionError(f"Could not verify corresponding-source sidecars: {exc}") from exc


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    manifest = subparsers.add_parser("manifest", help="resolve and write the source manifest")
    manifest.add_argument("--output", type=Path, default=DEFAULT_MANIFEST)

    download = subparsers.add_parser("download", help="download and verify source archives")
    download.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    download.add_argument("--output", type=Path, default=DEFAULT_SOURCE_DIR)
    download.add_argument("--include-runtime-assets", action="store_true")

    verify = subparsers.add_parser("verify", help="verify a hydrated source directory")
    verify.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    verify.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    verify.add_argument("--include-runtime-assets", action="store_true")
    verify.add_argument("--allow-incomplete", action="store_true")
    verify.add_argument("--require-receipt", action="store_true")
    verify.add_argument("--revision", help="revision recorded by a source receipt")
    verify.add_argument("--expected-version", help="public version expected for the source archive")
    for name in ("archive", "checksum", "metadata"):
        verify.add_argument(f"--{name}", type=Path, help="source archive sidecar verification input")

    bundle = subparsers.add_parser("bundle", help="hydrate sources and archive the project")
    bundle.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    bundle.add_argument("--output", type=Path, default=DEFAULT_SOURCE_DIR)
    bundle.add_argument(
        "--revision",
        default="HEAD",
        help="clean git tag or commit to archive (default: HEAD)",
    )
    bundle.add_argument("--include-runtime-assets", action="store_true")
    bundle.add_argument("--allow-incomplete", action="store_true")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = _parser().parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "manifest":
            write_manifest(args.output.resolve(), build_manifest())
            print(f"Wrote source manifest: {args.output.resolve()}")
            return 0

        manifest = load_manifest(args.manifest.resolve())
        if args.command == "download":
            downloaded = download_sources(
                manifest,
                args.output.resolve(),
                include_runtime_assets=args.include_runtime_assets,
            )
            print(f"Downloaded and verified {len(downloaded)} source archives")
            if manifest.get("blockers"):
                print("Manifest remains incomplete:")
                for blocker in manifest["blockers"]:
                    print(f"- {blocker}")
            return 0

        if args.command == "verify":
            if any((args.archive, args.checksum, args.metadata)):
                if not all((args.archive, args.checksum, args.metadata, args.revision, args.require_receipt, args.expected_version)):
                    raise SourceDistributionError(
                        "Archive verification requires --archive, --checksum, --metadata, --revision, --expected-version and --require-receipt"
                    )
                verify_archive_sidecars(
                    args.archive, args.checksum, args.metadata, args.manifest,
                    args.source_dir, version=args.expected_version, revision=args.revision,
                )
            verify_sources(
                manifest,
                args.source_dir.resolve(),
                allow_incomplete=args.allow_incomplete,
                include_runtime_assets=args.include_runtime_assets,
                require_receipt=args.require_receipt,
                revision=args.revision,
            )
            print("Verified source archives")
            return 0

        if args.command == "bundle":
            download_sources(
                manifest,
                args.output.resolve(),
                include_runtime_assets=args.include_runtime_assets,
            )
            verify_sources(
                manifest,
                args.output.resolve(),
                allow_incomplete=args.allow_incomplete,
                include_runtime_assets=args.include_runtime_assets,
            )
            _bundle_project_source(
                args.output.resolve(),
                revision=args.revision,
                expected_version=manifest["project_version"],
            )
            receipt = _write_receipt(
                args.output.resolve(),
                manifest,
                revision=args.revision,
                include_runtime_assets=args.include_runtime_assets,
            )
            verify_sources(
                manifest,
                args.output.resolve(),
                allow_incomplete=args.allow_incomplete,
                include_runtime_assets=args.include_runtime_assets,
                require_receipt=True,
                revision=args.revision,
            )
            print(f"Wrote source bundle: {args.output.resolve()}")
            print(f"Wrote source receipt: {receipt}")
            return 0
    except SourceDistributionError as exc:
        print(f"source-distribution: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
