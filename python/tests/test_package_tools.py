"""Tests for packaging smoke and release asset verification helpers."""

from __future__ import annotations

import hashlib
import http.client
import io
import json
import runpy
import shutil
import stat
import subprocess
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import pytest

import bounded_download
import check_versions
import fetch_release_assets
import package_smoke
import prune_bundle
import release_provenance
import verify_release_assets


TOOLS_DIR = Path(__file__).parent.parent / "tools"
REPO_ROOT = TOOLS_DIR.parents[1]
QT_PLUGINS = "_internal/PySide6/plugins"
UNUSED_QT_PLUGIN_FILES = (
    f"{QT_PLUGINS}/platforms/qdirect2d.dll",
    *(
        f"{QT_PLUGINS}/imageformats/{name}.dll"
        for name in ("qgif", "qicns", "qjpeg", "qtga", "qtiff", "qwbmp", "qwebp")
    ),
    *(
        f"{QT_PLUGINS}/tls/{name}.dll"
        for name in ("qcertonlybackend", "qopensslbackend")
    ),
    f"{QT_PLUGINS}/generic/qtuiotouchplugin.dll",
    f"{QT_PLUGINS}/networkinformation/qnetworklistmanager.dll",
)
# The Qt files and NumPy BLAS that the trimmed bundle must keep.
KEPT_PAYLOAD_FILES = (
    "_internal/PySide6/Qt6OpenGL.dll",
    "_internal/PySide6/QtOpenGL.pyd",
    f"{QT_PLUGINS}/platforms/qwindows.dll",
    f"{QT_PLUGINS}/platforms/qoffscreen.dll",
    f"{QT_PLUGINS}/platforms/qminimal.dll",
    f"{QT_PLUGINS}/imageformats/qico.dll",
    f"{QT_PLUGINS}/styles/qmodernwindowsstyle.dll",
    f"{QT_PLUGINS}/multimedia/windowsmediaplugin.dll",
    # NumPy ships its BLAS under a scipy-openblas name; it is not SciPy payload.
    "_internal/numpy.libs/libscipy_openblas64_-b788215d9d47792bcba3a2e2a7114320.dll",
)
REMOVED_BUNDLE_FILES = (
    *UNUSED_QT_PLUGIN_FILES,
    "_internal/scipy/optimize/_slsqplib.cp313-win_amd64.pyd",
    "_internal/scipy.libs/libscipy_openblas-197ee2fc9b4d071f7e048078cac74115.dll",
)


def test_release_outputs_are_ignored_without_hiding_source(tmp_path):
    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True)
    (tmp_path / ".gitignore").write_text(
        (REPO_ROOT / ".gitignore").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    outputs = ["AudioForge-v9.8.7-deepfilter.provenance.json"]
    for artifact in ("win64-ultra.7z", "win64.msi", "source.7z"):
        for suffix in ("", ".sha256", ".metadata.json"):
            outputs.append(f"AudioForge-v9.8.7-{artifact}{suffix}")
    outputs.extend([
        "AudioForge-v9.8.7-win64-ultra.7z.manifest.json",
        "AudioForge-v9.8.7-win64.msi.manifest.json",
    ])
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", *outputs, "python/mic_eq/new_source.py"],
        cwd=tmp_path, text=True, capture_output=True, check=True,
    )
    assert set(result.stdout.splitlines()) == set(outputs)


def _write_bundle_file(bundle: Path, relative_path: str) -> None:
    path = bundle / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")


def _native_extension_name() -> str:
    return "mic_eq_core" + package_smoke._expected_extension_suffix()


def _write_valid_build_info(bundle: Path, *, version: str | None = None) -> None:
    path = bundle / "_internal" / "audioforge-build.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "version": version or package_smoke._expected_version(),
            }
        ),
        encoding="utf-8",
    )


def _assert_pruned(bundle: Path, removed, relative_paths) -> None:
    assert sorted(path.as_posix() for path in removed) == sorted(relative_paths)
    assert not any((bundle / relative_path).exists() for relative_path in relative_paths)


def test_package_smoke_source_packaging_checks_pass():
    assert package_smoke.check_source_packaging() == []


def test_bundle_lists_include_every_qml_file():
    from tools.capture_repository_screenshots import _source_hashes

    qml_dir = REPO_ROOT / "python" / "mic_eq" / "ui" / "qml"
    files = sorted((path.name for path in qml_dir.glob("*.qml")), key=str.casefold)
    sources = "\n".join(
        path.read_text(encoding="utf-8") for path in (REPO_ROOT / "python" / "mic_eq").rglob("*.py")
    )
    entries = [line.split() for line in (qml_dir / "qmldir").read_text(encoding="utf-8").splitlines()]
    in_qmldir = {entry[-1] for entry in entries if entry}
    # A file that no qmldir line lists is a scene: a Python module loads it by name.
    components = [name for name in files if name in in_qmldir]
    assert [name for name in files if name not in in_qmldir and f'"{name}"' not in sources] == []
    named = [entry[-1].removesuffix(".qml") for entry in entries if entry]
    assert [name for name in named if name != "Look"] == sorted(
        (name for name in named if name != "Look"), key=str.casefold
    )
    assert named[0] == "Look" and {f"{name}.qml" for name in named} == set(components)

    lists = {
        "REQUIRED_BUNDLE_FILES": (package_smoke.REQUIRED_BUNDLE_FILES, "_internal/mic_eq/ui/qml/"),
        "_source_hashes": (list(_source_hashes()), "python/mic_eq/ui/qml/"),
    }
    expected = sorted((*files, "qmldir"), key=str.casefold)
    for label, (paths, prefix) in lists.items():
        listed = [path.removeprefix(prefix) for path in paths if path.startswith(prefix)]
        assert listed == expected, label


def test_package_smoke_requires_spec_to_exclude_scipy():
    spec = (REPO_ROOT / "AudioForge.spec").read_text(encoding="utf-8")
    assert package_smoke._spec_module_errors(spec) == []

    without = spec.replace('        "scipy",\n', "", 1)
    assert without != spec
    expected = ["AudioForge.spec must exclude scipy"]
    assert package_smoke._spec_module_errors(without) == expected
    # Listing it as a hidden import instead does not count as excluding it.
    hidden = without.replace('"json",', '"json", "scipy",', 1)
    assert package_smoke._spec_module_errors(hidden) == expected


def test_package_smoke_rejects_spec_that_excludes_or_drops_the_qtopengl_binding():
    spec = (REPO_ROOT / "AudioForge.spec").read_text(encoding="utf-8")
    hidden_import = '        "PySide6.QtOpenGL",\n'
    assert spec.count(hidden_import) == 1

    excluded = spec.replace('        "scipy",\n', f'{hidden_import}        "scipy",\n', 1)
    dropped = spec.replace(hidden_import, "", 1)
    moved = excluded.replace(hidden_import, "", 1)

    for broken in (excluded, dropped, moved):
        (error,) = package_smoke._spec_module_errors(broken)
        assert "PySide6.QtOpenGL in hiddenimports and not exclude it" in error


@pytest.mark.parametrize(
    "statement",
    [
        "import scipy",
        "import scipy.signal",
        "from scipy.signal import resample_poly",
        "from scipy import signal",
        "from scipy.optimize import least_squares",
        "import scipy.io as sio",
    ],
)
def test_package_smoke_rejects_app_imports_of_scipy(tmp_path, statement):
    package = tmp_path / "python" / "mic_eq" / "analysis"
    package.mkdir(parents=True)
    (package / "fine.py").write_text(
        "import numpy\nfrom mic_eq.analysis import signal_processing\n",
        encoding="utf-8",
    )
    assert package_smoke._scipy_imports(tmp_path) == []

    (package / "bad.py").write_text(f"def fit():\n    {statement}\n", encoding="utf-8")

    errors = package_smoke._scipy_imports(tmp_path)
    assert len(errors) == 1
    assert errors[0].startswith("python/mic_eq/analysis/bad.py imports scipy")
    assert errors[0].endswith("which is a development-only dependency")


def test_qml_hook_keeps_runtime_modules_without_editor_type_descriptions():
    hook = runpy.run_path(
        str(REPO_ROOT / "pyinstaller-hooks" / "hook-PySide6.QtQml.py")
    )

    assert not any(Path(source).suffix == ".qmltypes" for source, _ in hook["datas"])
    for module in hook["QML_MODULES"]:
        module_source = hook["_source"] / module
        assert (str(module_source / "qmldir"), str(hook["_destination"] / module)) in hook["datas"]
        assert any(Path(source).parent == module_source for source, _ in hook["binaries"])


def test_runtime_imports_work_without_scipy_and_optional_development_packages():
    result = subprocess.run(
        [sys.executable, "-c", """
import importlib.abc
import sys

class ExcludeOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        package = fullname.split('.')[0]
        if package in {
            'scipy', 'cffi', 'pycparser', 'charset_normalizer', 'typing_extensions', 'yaml'
        }:
            raise ModuleNotFoundError(fullname, name=fullname)

sys.meta_path.insert(0, ExcludeOptional())
from mic_eq.ui.main_window import MainWindow
import numpy as np
from mic_eq.analysis.signal_processing import resample_poly

x = np.random.default_rng(42).normal(size=480)
assert resample_poly(x, 1, 3).shape == (160,)
assert 'scipy' not in sys.modules
assert MainWindow is not None
"""],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(sys.platform != "win32", reason="Windows inherited stderr handle")
def test_noise_model_discovery_with_closed_stderr_pipe():
    result = subprocess.run(
        [sys.executable, "-c", """
import ctypes
from ctypes import wintypes
import msvcrt
import os
from mic_eq import AudioProcessor
from mic_eq.ui.app_bootstrap import configure_deepfilter_env

configure_deepfilter_env()
os.environ["AUDIOFORGE_ENABLE_DEEPFILTER"] = "1"
processor = AudioProcessor()
kernel = ctypes.WinDLL("kernel32", use_last_error=True)
kernel.GetStdHandle.argtypes = [wintypes.DWORD]
kernel.GetStdHandle.restype = wintypes.HANDLE
kernel.SetStdHandle.argtypes = [wintypes.DWORD, wintypes.HANDLE]
kernel.SetStdHandle.restype = wintypes.BOOL
previous = kernel.GetStdHandle(-12)
reader, writer = os.pipe()
os.close(reader)
assert kernel.SetStdHandle(-12, msvcrt.get_osfhandle(writer))
try:
    assert processor.list_noise_models()
finally:
    assert kernel.SetStdHandle(-12, previous)
    os.close(writer)
"""],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_build_script_propagates_pyinstaller_failure_code():
    source = (REPO_ROOT / "build_exe.ps1").read_text(encoding="utf-8")

    assert "$pyinstallerExitCode = $LASTEXITCODE" in source
    assert "exit $pyinstallerExitCode" in source


def test_msi_builder_accepts_the_wix_eula_only_when_asked():
    script = (REPO_ROOT / "build_msi.ps1").read_text(encoding="utf-8")
    workflow = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")

    assert script.index("if (-not $AcceptWixEula)") < script.index("eula accept wix7")
    assert workflow.count("build_msi.ps1") == workflow.count("-AcceptWixEula")


def test_msi_builder_accepts_explicit_python_path():
    source = (REPO_ROOT / "build_msi.ps1").read_text(encoding="utf-8")

    assert '[string]$PythonPath = ""' in source
    assert "Resolve-Path -LiteralPath $buildPython" in source
    assert "& $buildPython -c" in source


def test_cpython313_offline_imports_work_without_ssl(tmp_path):
    if sys.version_info < (3, 13):
        pytest.skip("portable runtime is CPython 3.13+")

    code = r'''
import importlib.abc
import logging
import os
import sys
import tempfile


class BlockSSL(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in {"_hashlib", "ssl", "_ssl"}:
            raise ModuleNotFoundError(f"blocked test import: {fullname}")
        return None


sys.meta_path.insert(0, BlockSSL())
sys.path.insert(0, "python")
os.environ["QT_QPA_PLATFORM"] = "offscreen"

with tempfile.TemporaryDirectory(prefix="audioforge-ssl-regression-") as root:
    os.environ["APPDATA"] = root
    import PySide6.QtCore
    import PySide6.QtGui
    import PySide6.QtWidgets
    import logging.handlers
    import hashlib
    import hmac
    import mic_eq.ui.app_bootstrap
    import mic_eq.update_check
    from mic_eq.app_logging import configure_app_logging

    assert mic_eq.update_check.parse_version("v1.26.0") == (1, 26, 0)

    assert hashlib.sha256(b"audioforge").hexdigest() == (
        "45c955234cd1a7df4065ce3e6c962fb24ae7bd0131330dd85ba8ee9d634418be"
    )
    assert hmac.new(b"key", b"audioforge", hashlib.sha256).hexdigest() == (
        "3a84935d64d89fb8cf1fb3f0688e33b9b5c299d07cf16acbf7c51bb354cb8b46"
    )
    log_file = configure_app_logging()
    # The handler opens the file on its first record, not at setup.
    logging.getLogger("probe").warning("startup probe")
    assert log_file.is_file()
    for handler in list(logging.getLogger().handlers):
        handler.close()
'''
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=package_smoke.REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_package_smoke_rejects_empty_models_directory(tmp_path):
    bundle = tmp_path / "AudioForge"
    (bundle / "_internal" / "models").mkdir(parents=True)
    (bundle / "AudioForge.exe").write_bytes(b"x")
    _write_bundle_file(bundle, "_internal/df.dll")
    _write_bundle_file(bundle, "_internal/onnxruntime.dll")
    _write_bundle_file(bundle, "_internal/onnxruntime_providers_shared.dll")
    _write_bundle_file(bundle, f"_internal/mic_eq/{_native_extension_name()}")
    (bundle / "_internal" / "example.dist-info").mkdir()

    errors = package_smoke.check_dist_bundle(bundle)

    assert any("DeepFilterNet3_ll_onnx.tar.gz" in error for error in errors)
    assert any("DeepFilterNet3_onnx.tar.gz" in error for error in errors)
    assert any("silero_vad.onnx" in error for error in errors)


def test_package_smoke_accepts_required_assets_and_metadata(tmp_path):
    bundle = tmp_path / "AudioForge"
    _write_valid_bundle(bundle)

    assert package_smoke.check_dist_bundle(bundle) == []


@pytest.mark.parametrize(
    ("omitted", "name"),
    [
        ("windowsmediaplugin.dll", "windowsmediaplugin.dll"),
        ("_internal/licenses/ONNXRuntime-LICENSE.txt", "ONNXRuntime-LICENSE.txt"),
    ],
    ids=["windows-audio-backend", "onnxruntime-license-notice"],
)
def test_package_smoke_requires_the_windows_audio_backend_and_licence_notice(tmp_path, omitted, name):
    bundle = tmp_path / "AudioForge"
    (bundle / "AudioForge.exe").parent.mkdir(parents=True)
    (bundle / "AudioForge.exe").write_bytes(b"x")
    for relative_path in package_smoke.REQUIRED_BUNDLE_FILES[1:]:
        if relative_path.endswith(omitted):
            continue
        _write_bundle_file(bundle, relative_path)
    _write_valid_build_info(bundle)
    _write_bundle_file(bundle, f"_internal/mic_eq/{_native_extension_name()}")

    errors = package_smoke.check_dist_bundle(bundle)

    assert any(name in error for error in errors)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows bundle layout (.pyd)")
def test_package_smoke_rejects_duplicate_native_extension(tmp_path):
    bundle = tmp_path / "AudioForge"
    (bundle / "AudioForge.exe").parent.mkdir(parents=True)
    (bundle / "AudioForge.exe").write_bytes(b"x")
    for relative_path in package_smoke.REQUIRED_BUNDLE_FILES[1:]:
        _write_bundle_file(bundle, relative_path)
    _write_bundle_file(bundle, f"_internal/mic_eq/{_native_extension_name()}")
    _write_bundle_file(bundle, f"_internal/mic_eq_core/{_native_extension_name()}")
    (bundle / "_internal" / "example.dist-info").mkdir()

    errors = package_smoke.check_dist_bundle(bundle)

    assert any("_internal/mic_eq_core/mic_eq_core*.pyd" in error for error in errors)


@pytest.mark.parametrize(
    ("extra_files", "message"),
    [
        (("_internal/mic_eq/mic_eq_core.foreign.pyd",), "foreign Python ABI extensions"),
        (("_internal/DirectML.dll",), "retired DirectML payload"),
        (("_internal/licenses/DirectML-LICENSE.txt",), "retired DirectML license notice"),
        (
            ("_internal/PySide6/avcodec-61.dll", "_internal/PySide6/plugins/multimedia/ffmpegmediaplugin.dll"),
            "unused Qt FFmpeg payload",
        ),
    ],
    ids=["foreign-python-abi-extension", "directml-payload", "directml-notice", "qt-ffmpeg-payload"],
)
def test_package_smoke_rejects_foreign_or_retired_bundle_payloads(tmp_path, extra_files, message):
    bundle = tmp_path / "AudioForge"
    (bundle / "AudioForge.exe").parent.mkdir(parents=True)
    (bundle / "AudioForge.exe").write_bytes(b"x")
    for relative_path in package_smoke.REQUIRED_BUNDLE_FILES[1:]:
        _write_bundle_file(bundle, relative_path)
    _write_bundle_file(bundle, f"_internal/mic_eq/{_native_extension_name()}")
    for relative_path in extra_files:
        _write_bundle_file(bundle, relative_path)

    errors = package_smoke.check_dist_bundle(bundle)

    assert any(message in error for error in errors)


def test_package_smoke_rejects_pythonwin_mfc(tmp_path):
    payload = tmp_path / "_internal" / "Pythonwin"
    payload.mkdir(parents=True)
    for name in ("win32ui.pyd", "mfc140u.dll"):
        (payload / name).write_bytes(b"unused")
    errors = package_smoke.check_dist_bundle(tmp_path)
    error = next(error for error in errors if "Pythonwin/MFC" in error)
    assert "win32ui.pyd" in error and "mfc140u.dll" in error


def test_prune_bundle_removes_duplicate_native_extension_only_when_packaged_copy_exists(
    tmp_path,
):
    bundle = tmp_path / "AudioForge"
    _write_bundle_file(bundle, f"_internal/mic_eq/{_native_extension_name()}")
    _write_bundle_file(bundle, f"_internal/mic_eq_core/{_native_extension_name()}")

    prune_bundle.prune_bundle(bundle)

    assert (
        bundle / "_internal" / "mic_eq" / _native_extension_name()
    ).is_file()
    assert not (bundle / "_internal" / "mic_eq_core").exists()


def test_prune_bundle_cli_refuses_a_folder_that_is_not_a_bundle(
    tmp_path, monkeypatch, capsys
):
    stray = tmp_path / "venv" / "Lib" / "ucrtbase.dll"
    stray.parent.mkdir(parents=True)
    stray.write_bytes(b"x")
    monkeypatch.setattr(sys, "argv", ["prune_bundle.py", str(tmp_path)])

    with pytest.raises(SystemExit) as raised:
        prune_bundle.main()

    assert raised.value.code == 2
    assert "is not an AudioForge bundle" in capsys.readouterr().err
    assert stray.is_file()


def test_prune_bundle_removes_foreign_python_abi_extension(tmp_path):
    bundle = tmp_path / "AudioForge"
    _write_bundle_file(bundle, f"_internal/mic_eq/{_native_extension_name()}")
    foreign = bundle / "_internal" / "mic_eq" / "mic_eq_core.foreign.pyd"
    foreign.write_bytes(b"x")

    prune_bundle.prune_bundle(bundle)

    assert not foreign.exists()


def test_prune_bundle_keeps_top_level_native_extension_without_packaged_copy(tmp_path):
    bundle = tmp_path / "AudioForge"
    _write_bundle_file(bundle, f"_internal/mic_eq_core/{_native_extension_name()}")

    prune_bundle.prune_bundle(bundle)

    assert (
        bundle / "_internal" / "mic_eq_core" / _native_extension_name()
    ).is_file()


def test_prune_bundle_removes_unused_qt_ffmpeg_payload_and_keeps_windows_backend(tmp_path):
    bundle = tmp_path / "AudioForge"
    relative_paths = (
        "_internal/PySide6/avcodec-61.dll",
        "_internal/PySide6/avformat-61.dll",
        "_internal/PySide6/avutil-59.dll",
        "_internal/PySide6/swresample-5.dll",
        "_internal/PySide6/swscale-8.dll",
        "_internal/PySide6/plugins/multimedia/ffmpegmediaplugin.dll",
    )
    for relative_path in relative_paths:
        _write_bundle_file(bundle, relative_path)
    windows_backend = bundle / "_internal/PySide6/plugins/multimedia/windowsmediaplugin.dll"
    windows_backend.parent.mkdir(parents=True, exist_ok=True)
    windows_backend.write_bytes(b"x")

    removed = prune_bundle.prune_bundle(bundle)

    _assert_pruned(bundle, removed, relative_paths)
    assert windows_backend.is_file()


def test_prune_bundle_matches_the_ffmpeg_payload_whatever_its_soname_version(tmp_path):
    bundle = tmp_path / "AudioForge"
    relative_paths = (
        "_internal/PySide6/avcodec-62.dll",
        "_internal/PySide6/avformat-62.dll",
        "_internal/PySide6/avutil-60.dll",
        "_internal/PySide6/swresample-6.dll",
        "_internal/PySide6/swscale-9.dll",
    )
    for relative_path in relative_paths:
        _write_bundle_file(bundle, relative_path)

    removed = prune_bundle.prune_bundle(bundle)

    _assert_pruned(bundle, removed, relative_paths)
    assert not prune_bundle.is_unused_ffmpeg_payload(Path("avcodec.dll.bak"))


def _prunable_bundle(bundle: Path) -> None:
    _write_bundle_file(bundle, "AudioForge.exe")
    _write_bundle_file(bundle, f"_internal/mic_eq/{_native_extension_name()}")
    _write_bundle_file(bundle, "_internal/PySide6/avcodec-61.dll")


def test_prune_bundle_cli_accepts_a_bundle_with_every_expected_payload(
    tmp_path, monkeypatch
):
    bundle = tmp_path / "AudioForge"
    _prunable_bundle(bundle)
    monkeypatch.setattr(sys, "argv", ["prune_bundle.py", str(bundle)])

    assert prune_bundle.main() == 0
    assert not (bundle / "_internal/PySide6/avcodec-61.dll").exists()


@pytest.mark.parametrize(
    ("missing", "message"),
    [
        ("_internal/PySide6/avcodec-61.dll", "FFmpeg"),
        (f"_internal/mic_eq/{_native_extension_name()}", "mic_eq_core"),
    ],
)
def test_prune_bundle_cli_fails_when_an_expected_payload_is_absent(
    tmp_path, monkeypatch, capsys, missing, message
):
    bundle = tmp_path / "AudioForge"
    _prunable_bundle(bundle)
    (bundle / missing).unlink()
    monkeypatch.setattr(sys, "argv", ["prune_bundle.py", str(bundle)])

    with pytest.raises(SystemExit) as raised:
        prune_bundle.main()

    assert raised.value.code == 1
    assert message in capsys.readouterr().err


def test_prune_bundle_cli_fails_when_the_packaged_extension_folder_is_absent(
    tmp_path, monkeypatch, capsys
):
    bundle = tmp_path / "AudioForge"
    _prunable_bundle(bundle)
    shutil.rmtree(bundle / "_internal" / "mic_eq")
    monkeypatch.setattr(sys, "argv", ["prune_bundle.py", str(bundle)])

    with pytest.raises(SystemExit) as raised:
        prune_bundle.main()

    assert raised.value.code == 1
    assert "_internal/mic_eq" in capsys.readouterr().err


def test_prune_bundle_keeps_dependency_dist_info_metadata(tmp_path):
    bundle = tmp_path / "AudioForge"
    metadata = bundle / "_internal/example.dist-info/METADATA"
    metadata.parent.mkdir(parents=True)
    metadata.write_text("Name: example\n", encoding="utf-8")

    prune_bundle.prune_bundle(bundle)

    assert metadata.is_file()


def test_package_smoke_rejects_external_windows_icu(tmp_path):
    bundle = tmp_path / "AudioForge"
    _write_bundle_file(bundle, "_internal/ICUUC.dll")
    assert any("app-local Windows ICU" in error for error in package_smoke.check_dist_bundle(bundle))


def test_prune_removes_image_plugins_with_excluded_qt_modules(tmp_path):
    bundle = tmp_path / "AudioForge"
    for plugin in ("qpdf.dll", "qsvg.dll", "qico.dll"):
        _write_bundle_file(bundle, f"_internal/PySide6/plugins/imageformats/{plugin}")
    assert any("without its Qt module" in error for error in package_smoke.check_dist_bundle(bundle))
    prune_bundle.prune_bundle(bundle)
    assert not any("without its Qt module" in error for error in package_smoke.check_dist_bundle(bundle))
    assert (bundle / "_internal/PySide6/plugins/imageformats/qico.dll").is_file()


def test_qt_inventory_rejects_unselected_modules_and_prunes_virtual_keyboard(tmp_path):
    bundle = tmp_path / "AudioForge"
    unused = (
        "Qt6VirtualKeyboard.dll", "Qt6MultimediaWidgets.dll",
        "QtMultimediaWidgets.pyd", "Qt6Quick3DUtils.dll",
        "plugins/qmltooling/qmldbg_debugger.dll",
        "plugins/platforminputcontexts/qtvirtualkeyboardplugin.dll",
    )
    for relative in (
        *unused, "Qt6Gui.dll", "Qt6Quick.dll", "plugins/platforms/qwindows.dll"
    ):
        _write_bundle_file(bundle, f"_internal/PySide6/{relative}")
    assert any("unselected Qt module" in error for error in package_smoke.check_dist_bundle(bundle))
    prune_bundle.prune_bundle(bundle)
    assert all(not (bundle / "_internal/PySide6" / relative).exists() for relative in unused)
    assert (bundle / "_internal/PySide6/Qt6Gui.dll").is_file()
    assert (bundle / "_internal/PySide6/Qt6Quick.dll").is_file()
    assert (bundle / "_internal/PySide6/plugins/platforms/qwindows.dll").is_file()
    assert not any("unselected Qt module" in error for error in package_smoke.check_dist_bundle(bundle))
    _write_bundle_file(bundle, "_internal/PySide6/Qt6Unexpected.dll")
    assert any("unselected Qt module" in error for error in package_smoke.check_dist_bundle(bundle))


def _write_valid_bundle(bundle: Path) -> None:
    for relative_path in package_smoke.REQUIRED_BUNDLE_FILES:
        _write_bundle_file(bundle, relative_path)
    _write_valid_build_info(bundle)
    _write_bundle_file(bundle, f"_internal/mic_eq/{_native_extension_name()}")


@pytest.mark.parametrize("returned", REMOVED_BUNDLE_FILES)
def test_package_smoke_rejects_payload_removed_from_the_bundle(tmp_path, returned):
    bundle = tmp_path / "AudioForge"
    _write_valid_bundle(bundle)
    for kept in KEPT_PAYLOAD_FILES:
        _write_bundle_file(bundle, kept)
    assert package_smoke.check_dist_bundle(bundle) == []

    _write_bundle_file(bundle, returned)

    (error,) = package_smoke.check_dist_bundle(bundle)
    assert "payload removed from the bundle" in error
    listed = error.split("payload removed from the bundle: ", 1)[1].split(", ")
    assert any(returned == item or returned.startswith(f"{item}/") for item in listed)


@pytest.mark.parametrize(
    "required",
    [
        # Loads the window icon; a missing plugin drops it silently.
        f"{QT_PLUGINS}/imageformats/qico.dll",
        # libshiboken imports it when the Qt Quick bindings load.
        "_internal/PySide6/QtOpenGL.pyd",
    ],
)
def test_package_smoke_requires_the_qt_files_the_trim_must_keep(tmp_path, required):
    bundle = tmp_path / "AudioForge"
    _write_valid_bundle(bundle)
    (bundle / required).unlink()

    errors = package_smoke.check_dist_bundle(bundle)

    assert errors == [f"{bundle} does not contain {required}"]


def test_prune_bundle_removes_unused_qt_plugins_and_keeps_the_used_ones(tmp_path):
    bundle = tmp_path / "AudioForge"
    _write_valid_bundle(bundle)
    for relative_path in (*UNUSED_QT_PLUGIN_FILES, *KEPT_PAYLOAD_FILES):
        _write_bundle_file(bundle, relative_path)
    assert any(
        "payload removed from the bundle" in error
        for error in package_smoke.check_dist_bundle(bundle)
    )

    prune_bundle.prune_bundle(bundle)

    assert not any((bundle / relative_path).exists() for relative_path in UNUSED_QT_PLUGIN_FILES)
    assert [path.name for path in (bundle / QT_PLUGINS / "tls").iterdir()] == ["qschannelbackend.dll"]
    assert all((bundle / relative_path).is_file() for relative_path in KEPT_PAYLOAD_FILES)
    assert package_smoke.check_dist_bundle(bundle) == []


def test_prune_bundle_removes_opengl32sw_and_windows_openssl_and_smoke_rejects_them(tmp_path):
    bundle = tmp_path / "AudioForge"
    _write_valid_bundle(bundle)
    extras = (
        "_internal/PySide6/opengl32sw.dll",
        "_internal/libcrypto-3.dll",
        "_internal/libssl-3.dll",
        "_internal/_ssl.pyd",
        "_internal/_hashlib.pyd",
    )
    for rel in extras:
        _write_bundle_file(bundle, rel)

    errors = package_smoke.check_dist_bundle(bundle)
    assert any("opengl32sw.dll" in error for error in errors)
    assert any("Windows OpenSSL" in error for error in errors)

    prune_bundle.prune_bundle(bundle)

    assert not any((bundle / rel).exists() for rel in extras)
    assert package_smoke.check_dist_bundle(bundle) == []


def test_prune_bundle_removes_system_ucrt_and_package_smoke_rejects_it(tmp_path):
    bundle = tmp_path / "AudioForge"
    ucrt = bundle / "_internal" / "ucrtbase.dll"
    api_set = bundle / "_internal" / "api-ms-win-crt-runtime-l1-1-0.dll"
    unrelated = bundle / "_internal" / "runtime.dll"
    for path in (ucrt, api_set, unrelated):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")

    errors = package_smoke.check_dist_bundle(bundle)
    assert any("app-local UCRT/API-set" in error for error in errors)

    removed = prune_bundle.prune_bundle(bundle)

    assert sorted(path.as_posix() for path in removed) == [
        "_internal/api-ms-win-crt-runtime-l1-1-0.dll",
        "_internal/ucrtbase.dll",
    ]
    assert not ucrt.exists()
    assert not api_set.exists()
    assert unrelated.is_file()


def test_package_smoke_historical_ucrt_exception_is_exact_and_version_bound(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(package_smoke, "_expected_version", lambda: "1.10.1")
    bundle = tmp_path / "AudioForge"
    _write_bundle_file(bundle, "AudioForge.exe")
    for relative_path in package_smoke.REQUIRED_BUNDLE_FILES[1:]:
        _write_bundle_file(bundle, relative_path)
    _write_valid_build_info(bundle, version="1.10.1")
    _write_bundle_file(
        bundle, f"_internal/mic_eq/{_native_extension_name()}"
    )
    for index in range(45):
        _write_bundle_file(
            bundle,
            f"_internal/api-ms-win-crt-historical-{index:02d}.dll",
        )
    _write_bundle_file(bundle, "_internal/ucrtbase.dll")

    assert (
        package_smoke.check_dist_bundle(
            bundle,
            allow_historical_ucrt_for_version="1.10.1",
        )
        == []
    )
    (bundle / "_internal/api-ms-win-crt-historical-00.dll").unlink()
    errors = package_smoke.check_dist_bundle(
        bundle,
        allow_historical_ucrt_for_version="1.10.1",
    )
    assert any("app-local UCRT/API-set" in error for error in errors)


def test_package_smoke_rejects_misplaced_decoy_assets(tmp_path):
    bundle = tmp_path / "AudioForge"
    (bundle / "AudioForge.exe").parent.mkdir(parents=True)
    (bundle / "AudioForge.exe").write_bytes(b"x")
    for relative_path in package_smoke.REQUIRED_BUNDLE_FILES[1:]:
        decoy_path = bundle / "_internal" / "decoys" / Path(relative_path).name
        decoy_path.parent.mkdir(parents=True, exist_ok=True)
        decoy_path.write_bytes(b"x")
    _write_bundle_file(bundle, "_internal/decoys/mic_eq_core.foreign.pyd")
    (bundle / "_internal" / "example.dist-info").mkdir()

    errors = package_smoke.check_dist_bundle(bundle)

    assert any("_internal/df.dll" in error for error in errors)
    assert any("does not contain _internal/mic_eq/mic_eq_core" in error for error in errors)


def test_package_smoke_rejects_stale_bundle_version(tmp_path):
    bundle = tmp_path / "AudioForge"
    for relative_path in package_smoke.REQUIRED_BUNDLE_FILES:
        _write_bundle_file(bundle, relative_path)
    build_info = bundle / "_internal" / "audioforge-build.json"
    build_info.write_text(
        json.dumps({"schema_version": 1, "version": "0.0.0"}),
        encoding="utf-8",
    )
    _write_bundle_file(bundle, f"_internal/mic_eq/{_native_extension_name()}")

    errors = package_smoke.check_dist_bundle(bundle)

    assert any("reports version '0.0.0'" in error for error in errors)


def test_verify_release_assets_reports_missing_and_hash_mismatch(tmp_path, monkeypatch):
    asset = tmp_path / "asset.bin"
    asset.write_bytes(b"actual")
    manifest = tmp_path / "release-assets.json"
    manifest.write_text(
        json.dumps(
            {
                "assets": [
                    {
                        "path": "asset.bin",
                        "size": 6,
                        "sha256": "0" * 64,
                    },
                    {
                        "path": "missing.bin",
                        "sha256": "0" * 64,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(verify_release_assets, "REPO_ROOT", tmp_path)

    errors = verify_release_assets.verify_assets(manifest)

    assert any("sha256 mismatch" in error for error in errors)
    assert any("missing.bin: missing" in error for error in errors)


def test_verify_release_assets_can_limit_to_hydrated_runtime(tmp_path, monkeypatch):
    runtime = tmp_path / "runtime.dll"
    runtime.write_bytes(b"runtime")
    manifest = tmp_path / "release-assets.json"
    manifest.write_text(
        json.dumps(
            {
                "assets": [
                    {
                        "path": "runtime.dll",
                        "size": runtime.stat().st_size,
                        "sha256": hashlib.sha256(runtime.read_bytes()).hexdigest(),
                    },
                    {"path": "source-build.dll", "sha256": "0" * 64},
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(verify_release_assets, "REPO_ROOT", tmp_path)

    assert verify_release_assets.verify_assets(manifest, {"runtime.dll"}) == []


def test_verify_release_assets_selected_paths_require_manifest_entries(
    tmp_path, monkeypatch
):
    runtime = tmp_path / "runtime.dll"
    runtime.write_bytes(b"runtime")
    manifest = tmp_path / "release-assets.json"
    manifest.write_text(
        json.dumps(
            {
                "assets": [
                    {
                        "path": "runtime.dll",
                        "size": runtime.stat().st_size,
                        "sha256": hashlib.sha256(runtime.read_bytes()).hexdigest(),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(verify_release_assets, "REPO_ROOT", tmp_path)

    errors = verify_release_assets.verify_assets(
        manifest, {"runtime.dll", "target/onnxruntime-cpu/lib/onnxruntime.dll"}
    )

    assert errors == [
        "target/onnxruntime-cpu/lib/onnxruntime.dll: manifest entry missing"
    ]


def test_verify_release_assets_rejects_absolute_and_traversal_paths(
    tmp_path, monkeypatch
):
    manifest = tmp_path / "release-assets.json"
    manifest.write_text(
        json.dumps(
            {
                "assets": [
                    {
                        "path": str(tmp_path / "asset.bin"),
                        "sha256": "0" * 64,
                    },
                    {
                        "path": "../asset.bin",
                        "sha256": "0" * 64,
                    },
                    {
                        "path": "asset.bin",
                        "bundle_path": "../bundle.bin",
                        "sha256": "0" * 64,
                    },
                    {
                        "path": r"C:\tmp\asset.bin",
                        "sha256": "0" * 64,
                    },
                    {
                        "path": r"models\..\asset.bin",
                        "sha256": "0" * 64,
                    },
                    {
                        "path": "asset.bin",
                        "bundle_path": r"models\..\bundle.bin",
                        "sha256": "0" * 64,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(verify_release_assets, "REPO_ROOT", tmp_path)

    errors = verify_release_assets.verify_assets(manifest)

    assert any("absolute path" in error for error in errors)
    assert any("'..' traversal" in error for error in errors)
    assert any("bundle_path" in error and "'..' traversal" in error for error in errors)
    assert any(
        r"C:\tmp\asset.bin" in error and "absolute path" in error for error in errors
    )
    assert any(r"models\..\asset.bin" in error for error in errors)
    assert any(r"models\..\bundle.bin" in error for error in errors)


def test_verify_release_assets_accepts_attested_source_build(tmp_path, monkeypatch):
    dll = tmp_path / "df.dll"
    dll.write_bytes(b"verified-source-build")
    for relative in release_provenance.DEEPFILTER_RECIPE_FILES:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if relative != "build-support/deepfilter/provenance.json":
            path.write_bytes(relative.encode("utf-8"))

    provenance = {
        "schema_version": 1,
        "upstream": {
            "repository": "https://github.com/Rikorose/DeepFilterNet.git",
            "commit": "a" * 40,
        },
        "build": {
            "target": "x86_64-pc-windows-msvc",
            "profile": "release-lto",
            "features": ["capi"],
            "default_features": False,
            "required_exports": ["df_create"],
            "tested_rust": "1.94.0 (x86_64-pc-windows-msvc)",
        },
        "tract_linalg_patch": {
            "archive_sha256": "b" * 64,
            "patched_cargo_toml_sha256": "c" * 64,
            "build_rs_sha256": "d" * 64,
        },
    }
    (tmp_path / "build-support/deepfilter/provenance.json").write_text(
        json.dumps(provenance), encoding="utf-8"
    )
    recipe_files = {
        relative: verify_release_assets.sha256_file(tmp_path / relative)
        for relative in release_provenance.DEEPFILTER_RECIPE_FILES
    }
    attestation = {
        "schema_version": 1,
        "kind": "audioforge.deepfilter.build",
        "output": {
            "name": "df.dll",
            "bytes": dll.stat().st_size,
            "sha256": verify_release_assets.sha256_file(dll),
        },
        "source": {
            "repository": provenance["upstream"]["repository"],
            "commit": provenance["upstream"]["commit"],
        },
        "recipe": {
            "files": recipe_files,
            "tract_linalg_archive_sha256": provenance["tract_linalg_patch"]["archive_sha256"],
            "tract_linalg_patched_manifest_sha256": provenance["tract_linalg_patch"]["patched_cargo_toml_sha256"],
            "tract_linalg_build_rs_sha256": provenance["tract_linalg_patch"]["build_rs_sha256"],
            "target": provenance["build"]["target"],
            "profile": provenance["build"]["profile"],
            "features": provenance["build"]["features"],
            "default_features": provenance["build"]["default_features"],
        },
        "toolchain": {"rustc": "rustc 1.94.0 (test)"},
        "abi": {"required_exports": provenance["build"]["required_exports"]},
    }
    (tmp_path / "attestation.json").write_text(
        json.dumps(attestation), encoding="utf-8"
    )
    manifest = tmp_path / "release-assets.json"
    manifest.write_text(
        json.dumps(
            {
                "assets": [
                    {
                        "path": "df.dll",
                        "size": 1,
                        "sha256": "0" * 64,
                        "origin": {
                            "status": "verified-source-build",
                            "attestation_path": "attestation.json",
                            "provenance": "build-support/deepfilter/provenance.json",
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(verify_release_assets, "REPO_ROOT", tmp_path)

    assert verify_release_assets.verify_assets(manifest) == []

    # A source build's DLL and receipt must both validate before either replaces
    # the installed pair. Recipe metadata is still checked against the checkout.
    staging = tmp_path / "staging"
    staging.mkdir()
    staged_dll = staging / "df.dll"
    staged_receipt = staging / "attestation.json"
    staged_dll.write_bytes(dll.read_bytes())
    valid_receipt = (tmp_path / "attestation.json").read_bytes()
    staged_receipt.write_text("{}")
    dll.write_bytes(b"previous-good-build")
    installed_receipt = tmp_path / "attestation.json"
    installed_receipt.write_bytes(b"previous-good-receipt")
    monkeypatch.setattr(fetch_release_assets, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(fetch_release_assets, "MANIFEST_PATH", manifest)
    with pytest.raises(RuntimeError, match="verification"):
        fetch_release_assets._install_verified_asset(
            staged_dll, dll, attestation=(staged_receipt, installed_receipt)
        )
    assert dll.read_bytes() == b"previous-good-build"
    assert installed_receipt.read_bytes() == b"previous-good-receipt"
    staged_receipt.write_bytes(valid_receipt)
    fetch_release_assets._install_verified_asset(
        staged_dll, dll, attestation=(staged_receipt, installed_receipt)
    )
    assert verify_release_assets.verify_assets(manifest) == []

    (tmp_path / "models/DeepFilterNet3_onnx.tar.gz").write_bytes(b"tampered")
    errors = verify_release_assets.verify_assets(manifest)
    assert any("recipe hash mismatch" in error for error in errors)


class _FakeOpener:
    def __init__(self, payload):
        self.payload = payload

    def open(self, request, timeout):
        return io.BytesIO(self.payload)


def test_fetch_release_assets_direct_download_writes_response(tmp_path, monkeypatch):
    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        lambda *handlers: _FakeOpener(b"pinned-model"),
    )
    destination = tmp_path / "silero_vad.onnx"

    fetch_release_assets._download_direct_url(
        "https://raw.githubusercontent.com/example/project/revision/silero_vad.onnx",
        destination,
    )

    assert destination.read_bytes() == b"pinned-model"


def test_fetch_release_assets_direct_download_rejects_oversized_response(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch_release_assets, "DIRECT_DOWNLOAD_MAX_BYTES", 4)
    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        lambda *handlers: _FakeOpener(b"too-large"),
    )
    destination = tmp_path / "silero_vad.onnx"

    with pytest.raises(RuntimeError, match="exceeded 4 bytes"):
        fetch_release_assets._download_direct_url(
            "https://raw.githubusercontent.com/example/project/revision/silero_vad.onnx",
            destination,
        )

    assert not destination.exists()


def test_fetch_release_assets_direct_download_does_not_follow_redirects():
    handler = bounded_download.NoRedirectHandler()
    request = urllib.request.Request(
        "https://raw.githubusercontent.com/example/project/revision/silero_vad.onnx"
    )

    redirected = handler.redirect_request(
        request, io.BytesIO(), 302, "Found", http.client.HTTPMessage(), "https://evil.example/x"
    )

    assert redirected is None


def test_fetch_release_assets_rejects_untrusted_direct_download_url(tmp_path):
    with pytest.raises(ValueError, match="trusted raw.githubusercontent.com HTTPS"):
        fetch_release_assets._download_direct_url(
            "https://example.invalid/silero_vad.onnx",
            tmp_path / "silero_vad.onnx",
        )


def test_fetch_pinned_archive_rejects_oversized_response(tmp_path, monkeypatch):
    payload = b"too-large"

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

        def geturl(self):
            return "https://api.nuget.org/v3-flatcontainer/example.runtime/1.0.0/example.runtime.1.0.0.nupkg"

    class Opener:
        def open(self, request, timeout):
            return Response(payload)

    monkeypatch.setattr(urllib.request, "build_opener", lambda *_: Opener())
    entry = {
        "source": "https://api.nuget.org/v3-flatcontainer/example.runtime/1.0.0/example.runtime.1.0.0.nupkg",
        "origin": {
            "archive_sha256": hashlib.sha256(payload).hexdigest(),
            "archive_size": len(payload) - 1,
        },
    }

    with pytest.raises(RuntimeError, match="exceeded its declared size"):
        fetch_release_assets._download_pinned_archive(entry, tmp_path, {})


def test_fetch_pinned_archive_rejects_unsafe_or_symlink_members(tmp_path):
    archive = tmp_path / "runtime.zip"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("../escape.dll", b"escape")

    with pytest.raises(RuntimeError, match="unsafe member path"):
        fetch_release_assets._extract_pinned_zip_member(
            archive, tmp_path / "extract", "package/runtime.dll"
        )

    symlink_archive = tmp_path / "symlink.zip"
    symlink = zipfile.ZipInfo("package/runtime.dll")
    symlink.create_system = 3
    symlink.external_attr = stat.S_IFLNK << 16
    with zipfile.ZipFile(symlink_archive, "w") as output:
        output.writestr(symlink, b"target")

    with pytest.raises(RuntimeError, match="symlink member"):
        fetch_release_assets._extract_pinned_zip_member(
            symlink_archive, tmp_path / "extract-symlink", "package/runtime.dll"
        )


def test_fetch_pinned_archive_refuses_a_host_outside_the_allowlist(tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr(
        urllib.request, "build_opener", lambda *_: opened.append(True) or None
    )
    payload = b"runtime"
    for url_field in ("source", "archive_url"):
        entry = {
            "source": "https://api.nuget.org/v3-flatcontainer/example.runtime/1.0.0/example.runtime.1.0.0.nupkg",
            "origin": {
                "archive_sha256": hashlib.sha256(payload).hexdigest(),
                "archive_size": len(payload),
            },
        }
        github = "https://github.com/example/runtime/releases/download/v1.0.0/runtime.zip"
        if url_field == "source":
            entry["source"] = github
        else:
            entry["origin"]["archive_url"] = github

        with pytest.raises(ValueError, match="trusted NuGet HTTPS host"):
            fetch_release_assets._download_pinned_archive(entry, tmp_path, {})
    assert not opened


def test_asset_manifest_keeps_only_the_requested_platform_and_shared_entries(tmp_path):
    def entry(path, platform=None):
        value = {"path": path, "sha256": "a" * 64}
        if platform:
            value["platform"] = platform
        return value

    manifest = tmp_path / "release-assets.json"
    manifest.write_text(
        json.dumps(
            {
                "assets": [
                    entry("runtime.dll", "windows"),
                    entry("libruntime.so", "linux"),
                    entry("models/model.onnx"),
                ]
            }
        ),
        encoding="utf-8",
    )

    for platform, native in (("windows", "runtime.dll"), ("linux", "libruntime.so")):
        loaded = verify_release_assets.load_asset_manifest(manifest, platform=platform)
        assert sorted(loaded.entries) == sorted([native, "models/model.onnx"])

    invalid = json.loads(manifest.read_text(encoding="utf-8"))
    invalid["assets"].append(entry("runtime.dylib", "macos"))
    invalid["assets"].append(entry("runtime.dll", "linux"))
    manifest.write_text(json.dumps(invalid), encoding="utf-8")
    with pytest.raises(ValueError) as raised:
        verify_release_assets.load_asset_manifest(manifest, platform="linux")
    assert "platform must be one of" in str(raised.value)
    assert "repeats asset path runtime.dll" in str(raised.value)


def test_repository_manifest_pins_a_linux_cpu_ort_archive():
    linux = verify_release_assets.load_asset_manifest(platform="linux")
    windows = verify_release_assets.load_asset_manifest(platform="windows")

    linux_runtime = [path for path in linux.entries if path.startswith("target/onnxruntime-cpu/")]
    assert linux_runtime == ["target/onnxruntime-cpu/lib/libonnxruntime.so.1.23.2"]
    assert not any(path.endswith(".so.1.23.2") for path in windows.entries)
    assert "df.dll" in windows.entries and "df.dll" not in linux.entries
    origin = linux.entries[linux_runtime[0]]["origin"]
    assert origin["archive_member"] == "runtimes/linux-x64/native/libonnxruntime.so"


def test_verify_release_assets_validates_pinned_archive_contract(tmp_path, monkeypatch):
    runtime = tmp_path / "runtime.dll"
    runtime.write_bytes(b"runtime")
    manifest = tmp_path / "release-assets.json"
    manifest.write_text(
        json.dumps(
            {
                "assets": [
                    {
                        "path": "runtime.dll",
                        "size": runtime.stat().st_size,
                        "sha256": hashlib.sha256(runtime.read_bytes()).hexdigest(),
                        "source": "https://api.nuget.org/v3-flatcontainer/example.runtime/1.0.0/example.runtime.1.0.0.nupkg",
                        "origin": {
                            "status": "verified-upstream-archive",
                            "runtime": "CPU-only Windows x64",
                            "archive_sha256": "a" * 64,
                            "archive_size": 123,
                            "archive_member": "package/runtime.dll",
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(verify_release_assets, "REPO_ROOT", tmp_path)

    assert verify_release_assets.verify_assets(manifest) == []

    invalid = json.loads(manifest.read_text(encoding="utf-8"))
    invalid["assets"][0]["origin"]["runtime"] = 1
    manifest.write_text(json.dumps(invalid), encoding="utf-8")
    errors = verify_release_assets.verify_assets(manifest)
    assert any("CPU-only runtime" in error for error in errors)


def test_repository_manifest_hydrates_every_cpu_ort_file_from_the_nuget_package():
    for platform in ("windows", "linux"):
        manifest = verify_release_assets.load_asset_manifest(platform=platform)
        for path, entry in manifest.entries.items():
            if not path.startswith("target/onnxruntime-cpu/"):
                continue
            source = urllib.parse.urlsplit(entry["source"])
            assert source.scheme == "https"
            assert source.hostname in verify_release_assets.PINNED_ARCHIVE_HOSTS
            assert source.path.endswith("/microsoft.ml.onnxruntime.1.23.2.nupkg")
            assert entry["origin"]["package"] == "Microsoft.ML.OnnxRuntime"
            assert entry["origin"]["archive_member"].startswith("runtimes/")


@pytest.mark.parametrize(
    "source",
    [
        "https://github.com/microsoft/onnxruntime/releases/download/v1.23.2/runtime.zip",
        "http://api.nuget.org/v3-flatcontainer/example.runtime/1.0.0/example.runtime.1.0.0.nupkg",
        "https://api.nuget.org.evil.example/example.runtime.1.0.0.nupkg",
        "https://user@api.nuget.org/v3-flatcontainer/example.runtime.1.0.0.nupkg",
    ],
)
def test_verify_release_assets_trusts_only_nuget_https_for_pinned_archives(
    tmp_path, monkeypatch, source
):
    runtime = tmp_path / "runtime.dll"
    runtime.write_bytes(b"runtime")
    manifest = tmp_path / "release-assets.json"
    manifest.write_text(
        json.dumps(
            {
                "assets": [
                    {
                        "path": "runtime.dll",
                        "size": runtime.stat().st_size,
                        "sha256": hashlib.sha256(runtime.read_bytes()).hexdigest(),
                        "source": source,
                        "origin": {
                            "status": "verified-upstream-archive",
                            "runtime": "CPU-only Windows x64",
                            "archive_sha256": "a" * 64,
                            "archive_size": 123,
                            "archive_member": "runtimes/win-x64/native/runtime.dll",
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(verify_release_assets, "REPO_ROOT", tmp_path)

    errors = verify_release_assets.verify_assets(manifest)

    assert len(errors) == 1
    assert errors[0].endswith("runtime.dll: pinned archive source URL is not trusted NuGet HTTPS")


def test_fetch_installs_a_nupkg_member_under_its_pinned_asset_name(tmp_path, monkeypatch):
    payload = b"\x7fELF runtime"
    package = tmp_path / "downloads" / "example.runtime.1.0.0.nupkg"
    package.parent.mkdir()
    with zipfile.ZipFile(package, "w") as output:
        output.writestr("[Content_Types].xml", b"<Types/>")
        output.writestr("runtimes/linux-x64/native/libruntime.so", payload)
    destination = "target/onnxruntime-cpu/lib/libruntime.so.1.0.0"
    manifest = tmp_path / "release-assets.json"
    manifest.write_text(json.dumps({"fallback_release_tag": "v1.0.0", "assets": [{
        "path": destination, "size": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "source": "https://api.nuget.org/v3-flatcontainer/example.runtime/1.0.0/example.runtime.1.0.0.nupkg",
        "origin": {"status": "verified-upstream-archive", "runtime": "CPU-only Linux x86_64",
                   "archive_sha256": hashlib.sha256(package.read_bytes()).hexdigest(),
                   "archive_size": package.stat().st_size,
                   "archive_member": "runtimes/linux-x64/native/libruntime.so"},
    }]}))
    monkeypatch.setattr(fetch_release_assets, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(verify_release_assets, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(fetch_release_assets, "MANIFEST_PATH", manifest)
    monkeypatch.setattr(fetch_release_assets.sys, "argv", ["fetch", "--only-cpu-runtime", "--force"])
    monkeypatch.setattr(fetch_release_assets, "_download_pinned_archive",
                        lambda _entry, _root, _cache: package)

    assert fetch_release_assets.main() == 0

    assert (tmp_path / destination).read_bytes() == payload
    assert not (tmp_path / "target/onnxruntime-cpu/lib/libruntime.so").exists()


def _silero_only_workspace(tmp_path, monkeypatch, served):
    model = b"silero"
    manifest = tmp_path / "release-assets.json"
    manifest.write_text(json.dumps({"fallback_release_tag": "v1.0.0", "assets": [
        {"path": "target/onnxruntime-cpu/lib/onnxruntime.dll", "size": 3,
         "sha256": hashlib.sha256(b"ort").hexdigest(),
         "source": "https://api.nuget.org/v3-flatcontainer/example.runtime/1.0.0/example.runtime.1.0.0.nupkg",
         "origin": {"status": "verified-upstream-archive", "runtime": "CPU-only Windows x64",
                    "archive_sha256": "a" * 64, "archive_size": 123,
                    "archive_member": "runtimes/win-x64/native/onnxruntime.dll"}},
        {"path": "models/other.onnx", "size": 5, "sha256": hashlib.sha256(b"other").hexdigest(),
         "source": "https://raw.githubusercontent.com/example/project/rev/other.onnx",
         "origin": {"status": "pinned-upstream-model"}},
        {"path": "models/silero_vad.onnx", "size": len(model),
         "sha256": hashlib.sha256(model).hexdigest(),
         "source": "https://raw.githubusercontent.com/example/project/rev/silero_vad.onnx",
         "origin": {"status": "pinned-upstream-model"}},
    ]}))
    downloads: list[str] = []

    def download(url, destination):
        downloads.append(url)
        destination.write_bytes(served)

    def refuse(*_args):
        raise AssertionError("only the Silero model may be fetched")

    monkeypatch.setattr(fetch_release_assets, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(verify_release_assets, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(fetch_release_assets, "MANIFEST_PATH", manifest)
    monkeypatch.setattr(fetch_release_assets.sys, "argv", ["fetch", "--only-silero-model", "--force"])
    monkeypatch.setattr(fetch_release_assets, "_download_direct_url", download)
    monkeypatch.setattr(fetch_release_assets, "_download_pinned_archive", refuse)
    monkeypatch.setattr(fetch_release_assets, "_release_asset_names", refuse)
    return tmp_path / "models/silero_vad.onnx", downloads


def test_fetch_only_silero_model_installs_just_the_pinned_model(tmp_path, monkeypatch):
    model, downloads = _silero_only_workspace(tmp_path, monkeypatch, b"silero")

    assert fetch_release_assets.main() == 0

    assert downloads == ["https://raw.githubusercontent.com/example/project/rev/silero_vad.onnx"]
    assert model.read_bytes() == b"silero"
    assert not (tmp_path / "models/other.onnx").exists()
    assert not (tmp_path / "target").exists()


@pytest.mark.parametrize("served", [b"", b"evil!!", b"silero-and-more"])
def test_fetch_only_silero_model_fails_on_a_mismatch_and_leaves_no_file(
    tmp_path, monkeypatch, served
):
    model, _downloads = _silero_only_workspace(tmp_path, monkeypatch, served)

    with pytest.raises(RuntimeError, match="verification"):
        fetch_release_assets.main()

    assert not model.exists()


def test_fetch_only_options_are_mutually_exclusive(monkeypatch):
    monkeypatch.setattr(
        fetch_release_assets.sys, "argv", ["fetch", "--only-cpu-runtime", "--only-silero-model"]
    )

    with pytest.raises(SystemExit) as exited:
        fetch_release_assets.main()

    assert exited.value.code == 2


def test_fetch_release_assets_default_tag_comes_from_manifest(tmp_path, monkeypatch):
    manifest = tmp_path / "release-assets.json"
    manifest.write_text(
        json.dumps({"fallback_release_tag": "v9.8.7", "assets": []}),
        encoding="utf-8",
    )
    monkeypatch.setattr(fetch_release_assets, "MANIFEST_PATH", manifest)

    assert fetch_release_assets._default_asset_source_tag() == "v9.8.7"


def test_fetch_source_asset_invokes_pinned_builder_without_release_fallback(
    tmp_path, monkeypatch
):
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        output = Path(command[command.index("-OutputPath") + 1])
        attestation = Path(command[command.index("-AttestationPath") + 1])
        output.write_bytes(b"source-built")
        attestation.parent.mkdir(parents=True, exist_ok=True)
        attestation.write_text("{}", encoding="utf-8")
        return ""

    monkeypatch.setattr(fetch_release_assets, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(fetch_release_assets.shutil, "which", lambda name: "pwsh.exe")
    monkeypatch.setattr(fetch_release_assets, "_run", fake_run)
    asset = {"name": "df.dll", "destination": Path("df.dll")}
    entry = {
        "path": "df.dll",
        "origin": {
            "status": "verified-source-build",
            "attestation_path": "target/deepfilter/df.dll.provenance.json",
        },
    }

    output = fetch_release_assets._build_source_asset(asset, entry, tmp_path / "tmp")

    assert output.read_bytes() == b"source-built"
    assert len(commands) == 1
    assert "build_deepfilter.ps1" in " ".join(commands[0])
    assert "gh" not in commands[0]
    assert not (tmp_path / "target/deepfilter/df.dll.provenance.json").exists()
    assert (tmp_path / "tmp/target/deepfilter/df.dll.provenance.json").is_file()


def _direct_asset_workspace(tmp_path, monkeypatch, installed_bytes):
    installed = tmp_path / "model.bin"
    installed.write_bytes(installed_bytes)
    manifest = tmp_path / "release-assets.json"
    manifest.write_text(json.dumps({
        "fallback_release_tag": "v1.0.0",
        "assets": [{
            "path": "model.bin", "size": 4, "sha256": hashlib.sha256(b"good").hexdigest(),
            "source": "https://raw.githubusercontent.com/example/project/rev/model.bin",
            "origin": {"status": "pinned-upstream-model"},
        }],
    }))
    downloads: list[str] = []

    def download(_url, destination):
        downloads.append(destination.name)
        destination.write_bytes(b"good")

    monkeypatch.setattr(fetch_release_assets, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(verify_release_assets, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(fetch_release_assets, "MANIFEST_PATH", manifest)
    monkeypatch.setattr(fetch_release_assets.sys, "argv", ["fetch"])
    monkeypatch.setattr(fetch_release_assets.shutil, "which", lambda _: "gh")
    monkeypatch.setattr(fetch_release_assets, "_download_direct_url", download)
    return installed, downloads


def test_an_existing_asset_that_fails_verification_is_replaced_not_skipped(tmp_path, monkeypatch):
    installed, downloads = _direct_asset_workspace(tmp_path, monkeypatch, b"swap")

    assert fetch_release_assets.main() == 0

    assert downloads == ["model.bin"]
    assert installed.read_bytes() == b"good"


def test_an_existing_asset_that_verifies_is_kept_without_downloading(tmp_path, monkeypatch):
    installed, downloads = _direct_asset_workspace(tmp_path, monkeypatch, b"good")

    assert fetch_release_assets.main() == 0

    assert downloads == []
    assert installed.read_bytes() == b"good"


@pytest.mark.parametrize("payload", [b"", b"evil", b"too-long-payload"])
@pytest.mark.parametrize("source_kind", ["direct", "release", "archive", "pinned"])
def test_forced_hydration_rejects_bad_bytes_before_replacing_asset(
    tmp_path, monkeypatch, payload, source_kind
):
    installed = tmp_path / "model.bin"
    installed.write_bytes(b"good")
    entry = {
        "path": "model.bin", "size": 4,
        "sha256": hashlib.sha256(b"good").hexdigest(),
    }
    if source_kind == "direct":
        entry.update(source="https://example.com/model.bin",
                     origin={"status": "pinned-upstream-model"})
    elif source_kind == "pinned":
        entry.update(source="https://api.nuget.org/v3-flatcontainer/example.runtime/1.0.0/example.runtime.1.0.0.nupkg",
                     origin={"status": "verified-upstream-archive", "runtime": "CPU-only Windows x64",
                             "archive_sha256": "a" * 64, "archive_size": 123,
                             "archive_member": "package/model.bin"})
    manifest = tmp_path / "release-assets.json"
    manifest.write_text(json.dumps({"fallback_release_tag": "v1.0.0", "assets": [entry]}))
    monkeypatch.setattr(fetch_release_assets, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(verify_release_assets, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(fetch_release_assets, "MANIFEST_PATH", manifest)
    monkeypatch.setattr(fetch_release_assets.sys, "argv", ["fetch", "--force"])
    monkeypatch.setattr(fetch_release_assets.shutil, "which", lambda _: "gh")
    monkeypatch.setattr(fetch_release_assets, "_release_asset_names", lambda *_: {
        "model.bin" if source_kind == "release" else "AudioForge-test-win64-ultra.7z"
    })
    monkeypatch.setattr(fetch_release_assets, "_download_direct_url",
                        lambda _url, dest: dest.write_bytes(payload))
    monkeypatch.setattr(fetch_release_assets, "_download_asset",
                        lambda _tag, _repo, name, dest: (dest / name).write_bytes(payload))

    def extract(_archive, root, relative):
        output = root / relative
        output.parent.mkdir(parents=True)
        output.write_bytes(payload)
        return output

    monkeypatch.setattr(fetch_release_assets, "_extract_archive_asset", extract)
    monkeypatch.setattr(fetch_release_assets, "_download_pinned_archive",
                        lambda _entry, root, _cache: root / "archive.zip")
    monkeypatch.setattr(fetch_release_assets, "_extract_pinned_zip_member", extract)
    with pytest.raises(RuntimeError, match="verification"):
        fetch_release_assets.main()
    assert installed.read_bytes() == b"good"


@pytest.mark.parametrize(
    ("readme", "releasing", "message"),
    [
        (
            "The fallback release is pinned once in `release-assets.json`.\n"
            "fetch_release_assets.py --release-tag v1.8.0\n",
            "fetch_release_assets.py\n",
            "stale fallback tag",
        ),
        (
            "The fallback release is pinned once in `release-assets.json`.\n",
            "fetch_release_assets.py --release-tag v1.8.0\n",
            "RELEASING.md.*stale fallback tag",
        ),
    ],
    ids=["readme", "releasing"],
)
def test_version_check_rejects_a_stale_hydration_tag_in_readme_or_releasing(tmp_path, monkeypatch, readme, releasing, message):
    (tmp_path / "python" / "tools").mkdir(parents=True)
    (tmp_path / "release-assets.json").write_text(
        json.dumps({"fallback_release_tag": "v1.10.0"}),
        encoding="utf-8",
    )
    (tmp_path / "README.md").write_text(readme, encoding="utf-8")
    (tmp_path / "RELEASING.md").write_text(releasing, encoding="utf-8")
    (tmp_path / "python" / "tools" / "fetch_release_assets.py").write_text(
        "default=_default_asset_source_tag()\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(check_versions, "REPO_ROOT", tmp_path)

    with pytest.raises(ValueError, match=message):
        check_versions._check_release_asset_hydration()


def test_version_check_rejects_static_current_archive_claims(tmp_path, monkeypatch):
    (tmp_path / "release-notes").mkdir()
    (tmp_path / "README.md").write_text(
        "The exact release archive is 123,456 bytes.\n", encoding="utf-8"
    )
    (tmp_path / "release-notes" / "release-notes-v9.8.7.md").write_text(
        "Use the generated checksum sidecar.\n", encoding="utf-8"
    )
    monkeypatch.setattr(check_versions, "REPO_ROOT", tmp_path)

    with pytest.raises(ValueError, match="exact release archive"):
        check_versions._check_no_static_current_archive_claims("9.8.7")


def test_version_check_accepts_generated_archive_sidecar_references(
    tmp_path, monkeypatch
):
    (tmp_path / "release-notes").mkdir()
    for path in (
        tmp_path / "README.md",
        tmp_path / "release-notes" / "release-notes-v9.8.7.md",
    ):
        path.write_text(
            "Use generated archive metadata and checksum sidecars.\n",
            encoding="utf-8",
        )
    monkeypatch.setattr(check_versions, "REPO_ROOT", tmp_path)

    check_versions._check_no_static_current_archive_claims("9.8.7")


# A release candidate is covered by its final version's entry.
@pytest.mark.parametrize(
    ("version_text", "heading"),
    [("9.8.7", "## v9.8.7 - 2026-10-18"), ("9.8.7rc1", "## v9.8.7")],
)
def test_version_check_requires_a_changelog_entry_for_the_version(
    tmp_path, monkeypatch, version_text, heading
):
    monkeypatch.setattr(check_versions, "REPO_ROOT", tmp_path)
    version = check_versions.parse_version(version_text)
    (tmp_path / "CHANGELOG.md").write_text("# Changelog\n\n## v9.8.6\n", encoding="utf-8")

    with pytest.raises(ValueError, match="no '## v9.8.7' entry"):
        check_versions._check_changelog_entry(version)

    (tmp_path / "CHANGELOG.md").write_text(heading + "\n", encoding="utf-8")
    check_versions._check_changelog_entry(version)


def test_version_check_rejects_extra_release_notes(tmp_path, monkeypatch):
    notes = tmp_path / "release-notes"
    notes.mkdir()
    (notes / "release-notes-v9.8.7.md").write_text("Notes.\n", encoding="utf-8")
    monkeypatch.setattr(check_versions, "REPO_ROOT", tmp_path)
    version = check_versions.parse_version("9.8.7")

    check_versions._check_only_current_release_notes(version)

    (notes / "release-notes-v9.8.6.md").write_text("Old.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must hold only release-notes-v9.8.7.md"):
        check_versions._check_only_current_release_notes(version)
