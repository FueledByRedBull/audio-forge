"""Tests for packaging smoke and release asset verification helpers."""

from __future__ import annotations

import copy
import hashlib
import http.client
import io
import os
import runpy
import shutil
import json
import stat
import subprocess
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import pytest


import bounded_download
import prune_bundle
import package_smoke
import verify_release_assets
import fetch_release_assets
import release_provenance
import check_versions
import run_semgrep
import check_workflows
from test_linux_release_workflow import _ci_errors, _drop, _gate_errors, _workflow


TOOLS_DIR = Path(__file__).parent.parent / "tools"
QT_PLUGINS = "_internal/PySide6/plugins"
UNUSED_QT_PLUGIN_FILES = (
    f"{QT_PLUGINS}/platforms/qdirect2d.dll",
    *(
        f"{QT_PLUGINS}/imageformats/{name}.dll"
        for name in ("qgif", "qicns", "qjpeg", "qtga", "qtiff", "qwbmp", "qwebp")
    ),
    *(
        f"{QT_PLUGINS}/tls/{name}.dll"
        for name in ("qcertonlybackend", "qopensslbackend", "qschannelbackend")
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
        (TOOLS_DIR.parents[1] / ".gitignore").read_text(encoding="utf-8"),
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


OPENSSL_PAYLOAD_FILES = (
    "_internal/_ssl.pyd",
    "_internal/_hashlib.pyd",
    "_internal/libssl-3.dll",
    "_internal/libcrypto-3.dll",
)


def _assert_pruned(bundle: Path, removed, relative_paths) -> None:
    assert sorted(path.as_posix() for path in removed) == sorted(relative_paths)
    assert not any((bundle / relative_path).exists() for relative_path in relative_paths)


def test_package_smoke_source_packaging_checks_pass():
    assert package_smoke.check_source_packaging() == []


def test_bundle_path_baseline_includes_required_runtime_files():
    baseline_path = TOOLS_DIR.parents[1] / "evaluation" / "release-bundle-path-baseline.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))

    assert set(package_smoke.REQUIRED_BUNDLE_FILES) <= set(baseline["paths"])


def test_bundle_lists_include_every_qml_file():
    from tools.capture_repository_screenshots import _source_hashes

    root = TOOLS_DIR.parents[1]
    qml_dir = root / "python" / "mic_eq" / "ui" / "qml"
    files = sorted((path.name for path in qml_dir.glob("*.qml")), key=str.casefold)
    sources = "\n".join(
        path.read_text(encoding="utf-8") for path in (root / "python" / "mic_eq").rglob("*.py")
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

    baselines = [
        json.loads((root / "evaluation" / name).read_text(encoding="utf-8"))["paths"]
        for name in ("release-bundle-path-baseline.json", "release-bundle-path-baseline-linux.json")
    ]
    lists = {
        "REQUIRED_BUNDLE_FILES": (package_smoke.REQUIRED_BUNDLE_FILES, "_internal/mic_eq/ui/qml/"),
        "_source_hashes": (list(_source_hashes()), "python/mic_eq/ui/qml/"),
        "windows baseline": (baselines[0], "_internal/mic_eq/ui/qml/"),
        "linux baseline": (baselines[1], "_internal/mic_eq/ui/qml/"),
    }
    expected = sorted((*files, "qmldir"), key=str.casefold)
    for label, (paths, prefix) in lists.items():
        listed = [path.removeprefix(prefix) for path in paths if path.startswith(prefix)]
        assert listed == expected, label


def test_bundle_path_baseline_omits_payload_removed_from_the_bundle():
    baseline_path = TOOLS_DIR.parents[1] / "evaluation" / "release-bundle-path-baseline.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    removed = (
        *(path.as_posix() for path in prune_bundle.UNUSED_QT_PLUGIN_PATHS),
        *package_smoke.SCIPY_BUNDLE_DIRS,
    )

    assert not [
        path
        for path in baseline["paths"]
        if any(path == root or path.startswith(f"{root}/") for root in removed)
    ]
    assert set(KEPT_PAYLOAD_FILES) <= set(baseline["paths"])


def test_package_smoke_requires_spec_to_exclude_scipy():
    spec = (TOOLS_DIR.parents[1] / "AudioForge.spec").read_text(encoding="utf-8")
    assert package_smoke._spec_module_errors(spec) == []

    without = spec.replace('        "scipy",\n', "", 1)
    assert without != spec
    expected = ["AudioForge.spec must exclude scipy"]
    assert package_smoke._spec_module_errors(without) == expected
    # Listing it as a hidden import instead does not count as excluding it.
    hidden = without.replace('"json",', '"json", "scipy",', 1)
    assert package_smoke._spec_module_errors(hidden) == expected


def test_package_smoke_rejects_spec_that_excludes_or_drops_the_qtopengl_binding():
    spec = (TOOLS_DIR.parents[1] / "AudioForge.spec").read_text(encoding="utf-8")
    hidden_import = '        "PySide6.QtOpenGL",\n'
    assert spec.count(hidden_import) == 1

    excluded = spec.replace('        "ssl",\n', f'{hidden_import}        "ssl",\n', 1)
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
        str(TOOLS_DIR.parents[1] / "pyinstaller-hooks" / "hook-PySide6.QtQml.py")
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
        cwd=TOOLS_DIR.parents[1],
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
        cwd=TOOLS_DIR.parents[1],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_workflow_action_parser_covers_inline_and_named_steps():
    source = (
        "      - uses: actions/checkout@" + "a" * 40 + "\n"
        "      - name: Audit\n"
        "        uses: rustsec/audit-check@" + "b" * 40 + "\n"
    )

    assert check_workflows.ACTION_REF.findall(source) == [
        ("actions/checkout", "a" * 40),
        ("rustsec/audit-check", "b" * 40),
    ]


def test_workflow_policy_rejects_mutable_action_reference(tmp_path, monkeypatch):
    source = _workflow_text("ci.yml")
    action, ref = check_workflows.ACTION_REF.findall(source)[0]
    (tmp_path / "ci.yml").write_text(source.replace(f"{action}@{ref}", f"{action}@v7"), encoding="utf-8")
    monkeypatch.setattr(check_workflows, "WORKFLOW_DIR", tmp_path)
    assert any("not pinned to a commit SHA" in error for error in check_workflows.check_workflows())


def test_repository_workflow_release_gates_are_current():
    assert check_workflows.check_workflows() == []


DEV_AUDIT = "pip_audit --require-hashes -r requirements/dev.txt --disable-pip"
RUNTIME_AUDIT = "pip_audit --require-hashes -r requirements/runtime.txt --disable-pip"
MCP_IGNORE = "--ignore-vuln CVE-2026-59951"
OTEL_IGNORE = "--ignore-vuln CVE-2026-114603 --ignore-vuln CVE-2026-126360"
MCP_SDK_IGNORES = (
    " --ignore-vuln CVE-2026-116684 --ignore-vuln CVE-2026-116685 --ignore-vuln CVE-2026-116686"
    " --ignore-vuln CVE-2026-115563"
)
WCMATCH_IGNORE = " --ignore-vuln CVE-2026-132276"


def _workflow_text(name):
    return (check_workflows.WORKFLOW_DIR / name).read_text(encoding="utf-8")


def _cases(*rows):
    """Rows of (*arguments, message) as cases the message names, numbered where it repeats."""
    names = [row[-1] for row in rows]
    return [
        pytest.param(*row, id=f"{name} #{names[:index].count(name) + 1}" if names.count(name) > 1 else name)
        for index, (row, name) in enumerate(zip(rows, names))
    ]


def _audit_ignore_errors(tmp_path, monkeypatch, audit, replacement, dev_lock=None):
    source = _workflow_text("ci.yml")
    assert audit in source
    (tmp_path / "ci.yml").write_text(source.replace(audit, replacement), encoding="utf-8")
    monkeypatch.setattr(check_workflows, "WORKFLOW_DIR", tmp_path)
    if dev_lock is not None:
        lock = tmp_path / "dev.txt"
        lock.write_text(dev_lock, encoding="utf-8")
        monkeypatch.setattr(check_workflows, "DEV_LOCK_PATH", lock)
    return "; ".join(check_workflows.check_workflows())


# Spellings pip-audit accepts: extra whitespace, argparse prefixes of
# --ignore-vuln (--ig and longer) and a PowerShell backtick continuation.
@pytest.mark.parametrize(
    ("audit", "replacement", "dev_lock", "messages"),
    [
        *(
            pytest.param(
                DEV_AUDIT, f"{DEV_AUDIT} {flag}", None,
                ("CVE-2000-0001", "not an allowed audit ignore"), id=f"spelling-{name}",
            )
            for name, flag in (
                ("single-space", "--ignore-vuln CVE-2000-0001"),
                ("double-space", "--ignore-vuln  CVE-2000-0001"),
                ("tab", "--ignore-vuln\tCVE-2000-0001"),
                ("prefix-ignore", "--ignore CVE-2000-0001"),
                ("prefix-ignore-v", "--ignore-v CVE-2000-0001"),
                ("prefix-equals", "--ig=CVE-2000-0001"),
                ("quoted", '--ignore-vuln "CVE-2000-0001"'),
                ("backtick-continuation", "`\n          --ignore-vuln CVE-2000-0001"),
            )
        ),
        *(
            pytest.param(
                RUNTIME_AUDIT,
                f"{RUNTIME_AUDIT.replace('requirements/runtime.txt', path)} {MCP_IGNORE}",
                None, ("runtime lock audit must not ignore",), id=f"runtime-audit-{name}",
            )
            for name, path in (("slash", "requirements/runtime.txt"), ("backslash", "requirements\\runtime.txt"))
        ),
        pytest.param(
            DEV_AUDIT, f"{DEV_AUDIT} {MCP_IGNORE}", "mcp==1.30.0\n",
            ("CVE-2026-59951", "mcp==1.29.0"), id="dev-lock-moved-past-its-package",
        ),
        pytest.param(
            f"{DEV_AUDIT} {MCP_IGNORE} {OTEL_IGNORE}",
            f"{DEV_AUDIT} {MCP_IGNORE} {OTEL_IGNORE} --ignore-vuln CVE-2000-0001", None,
            ("CVE-2000-0001 is not an allowed audit ignore",), id="third-pip-audit-ignore",
        ),
        pytest.param(
            "cargo audit --deny warnings\n", "cargo audit --deny warnings --ignore RUSTSEC-2024-0436\n", None,
            ("cargo audit ignores ['RUSTSEC-2024-0436'], expected []",),
            id="rustsec-ignore-on-the-application-lock",
        ),
        pytest.param(
            DEV_AUDIT, "pip_audit -r requirements/dev.txt --ignore-vuln CVE-2000-0001 --require-hashes", None,
            ("CVE-2000-0001", "not an allowed audit ignore"), id="flags-in-another-order",
        ),
        pytest.param(
            "--ignore RUSTSEC-2026-0319", "--ignore RUSTSEC-2000-0001", None,
            ("cargo audit ignores", "RUSTSEC-2026-0319"), id="deepfilter-advisory-replaced",
        ),
        pytest.param(
            "--file build-support/deepfilter/Cargo.lock", "--file Cargo.lock", None,
            ("ci.yml: missing a cargo audit of build-support/deepfilter/Cargo.lock",),
            id="deepfilter-audit-dropped",
        ),
    ],
)
def test_audit_ignore_edits_are_rejected(tmp_path, monkeypatch, audit, replacement, dev_lock, messages):
    errors = _audit_ignore_errors(tmp_path, monkeypatch, audit, replacement, dev_lock)

    for message in messages:
        assert message in errors


@pytest.mark.parametrize("workflow", ["ci.yml", "release-package.yml"])
def test_dev_audit_ignores_exactly_the_semgrep_pinned_advisories(workflow):
    workflow_file = check_workflows.WORKFLOW_DIR / workflow
    source = workflow_file.read_text(encoding="utf-8")
    assert f"{DEV_AUDIT} {MCP_IGNORE} {OTEL_IGNORE}{MCP_SDK_IGNORES}{WCMATCH_IGNORE}\n" in source
    assert set(check_workflows.AUDIT_IGNORES) == {
        "CVE-2026-59951", "CVE-2026-114603", "CVE-2026-126360", "CVE-2026-116684", "CVE-2026-116685",
        "CVE-2026-116686", "CVE-2026-115563", "CVE-2026-132276",
    }
    dev_lock = check_workflows.DEV_LOCK_PATH.read_text(encoding="utf-8")
    for package, version in check_workflows.AUDIT_IGNORES.values():
        assert f"\n{package}=={version} " in dev_lock


@pytest.mark.parametrize(
    ("lock", "stale", "count"),
    [
        ("mcp==1.29.0\nopentelemetry-api==1.45.1\nwcmatch==8.5.2\n", "CVE-2026-114603", 2),
        ("mcp==1.30.0\nopentelemetry-api==1.37.0\nwcmatch==8.5.2\n", "CVE-2026-59951", 5),
        ("mcp==1.29.0\nopentelemetry-api==1.37.0\nwcmatch==11.2\n", "CVE-2026-132276", 1),
    ],
)
def test_each_audit_ignore_is_rejected_once_its_own_package_moves(
    tmp_path, monkeypatch, lock, stale, count
):
    errors = _audit_ignore_errors(
        tmp_path,
        monkeypatch,
        f"{DEV_AUDIT} {MCP_IGNORE} {OTEL_IGNORE}",
        f"{DEV_AUDIT} {MCP_IGNORE} {OTEL_IGNORE}",
        dev_lock=lock,
    )

    assert errors.count("needs dev.txt to pin") == count
    assert stale in errors and "remove the ignore" in errors


def test_ci_uploads_semgrep_results_with_scoped_code_scanning_permission():
    workflow = _workflow("ci.yml")
    triggers = workflow.get("on", workflow.get(True))
    assert set(triggers) == {"push", "pull_request"}
    assert triggers["push"] == {
        "branches": ["master"],
    }
    semgrep_job = workflow["jobs"]["semgrep"]
    assert semgrep_job["permissions"] == {
        "contents": "read",
        "security-events": "write",
    }
    upload = next(
        step
        for step in semgrep_job["steps"]
        if step.get("name") == "Upload Semgrep results to GitHub Code Scanning"
    )
    assert upload["uses"].startswith("github/codeql-action/upload-sarif@")
    assert upload["with"] == {
        "sarif_file": "semgrep-results.sarif",
        "category": "semgrep",
    }
    assert upload["if"] == (
        "always() && github.event_name == 'push' && "
        "hashFiles('semgrep-results.sarif') != ''"
    )
    artifact = next(
        step
        for step in semgrep_job["steps"]
        if step.get("name") == "Upload Semgrep SARIF"
    )
    assert artifact["uses"].startswith("actions/upload-artifact@")
    assert artifact["if"] == "always() && hashFiles('semgrep-results.sarif') != ''"
    assert artifact["with"]["path"] == "semgrep-results.sarif"
    assert artifact["with"]["if-no-files-found"] == "error"

    errors: list[str] = []
    check_workflows._check_permissions("ci.yml", workflow, errors)
    assert errors == []


@pytest.mark.parametrize(
    ("scope", "permissions"),
    [
        ("top", {"contents": "write"}),
        ("top", "write-all"),
        ("semgrep", {"contents": "read", "security-events": "write", "actions": "write"}),
        ("semgrep", "write-all"),
        ("static", {"security-events": "write"}),
        ("pytest", {"security-events": "write"}),
        ("python", {"contents": "write"}),
        ("rust-stress", "write-all"),
    ],
)
def test_workflow_permission_checker_rejects_unapproved_writes(scope, permissions):
    workflow = _workflow("ci.yml")
    target = workflow if scope == "top" else workflow["jobs"][scope]
    target["permissions"] = permissions
    errors: list[str] = []
    check_workflows._check_permissions("ci.yml", workflow, errors)
    assert errors


def test_build_script_propagates_pyinstaller_failure_code():
    source = (check_workflows.REPO_ROOT / "build_exe.ps1").read_text(encoding="utf-8")

    assert "$pyinstallerExitCode = $LASTEXITCODE" in source
    assert "exit $pyinstallerExitCode" in source


def test_msi_builder_accepts_the_wix_eula_only_when_asked():
    script = (check_workflows.REPO_ROOT / "build_msi.ps1").read_text(encoding="utf-8")
    workflow = _workflow_text("release-package.yml")

    assert script.index("if (-not $AcceptWixEula)") < script.index("eula accept wix7")
    assert workflow.count("build_msi.ps1") == workflow.count("-AcceptWixEula")


def test_msi_builder_accepts_explicit_python_path():
    source = (check_workflows.REPO_ROOT / "build_msi.ps1").read_text(
        encoding="utf-8"
    )

    assert '[string]$PythonPath = ""' in source
    assert "Resolve-Path -LiteralPath $buildPython" in source
    assert "& $buildPython -c" in source


def test_release_build_selects_python_313_and_pinned_cpu_ort_explicitly():
    workflow = _workflow_text("release-package.yml")
    errors: list[str] = []

    check_workflows._check_python_runtime("release-package.yml", workflow, errors)

    assert errors == []


def test_release_metadata_checks_each_native_version_command_immediately():
    workflow = _workflow_text("release-package.yml")
    lines = workflow.splitlines()

    msi_index = next(
        index
        for index, line in enumerate(lines)
        if "$msiVersion =" in line
    )
    prerelease_index = next(
        index
        for index, line in enumerate(lines)
        if "$isPrerelease =" in line
    )

    assert lines[msi_index + 1].strip().startswith("if ($LASTEXITCODE -ne 0")
    assert lines[prerelease_index + 1].strip().startswith("if ($LASTEXITCODE -ne 0")
    assert '$isPrerelease -notin @("true", "false")' in lines[prerelease_index + 1]
    assert (
        "if ($LASTEXITCODE -ne 0 -or $sourceRevision -notmatch"
        in workflow
    )
    assert "if ($LASTEXITCODE -ne 0 -or $tagCommit -ne $env:AF_SOURCE_REVISION)" in workflow


def test_ci_workflow_hydrates_cpu_ort_in_every_native_job():
    source = _workflow_text("ci.yml")
    errors: list[str] = []

    check_workflows._check_required_gates("ci.yml", source, errors)

    assert errors == []
    assert source.count("fetch_release_assets.py --only-cpu-runtime --force") == len(
        check_workflows.CI_CPU_RUNTIME_JOBS
    )


def _set_step_run(job, name, run):
    next(step for step in job["steps"] if step.get("name") == name)["run"] = run


def _narrow_deepfilter_cache_key(jobs):
    restore = _step_named(jobs["rust-tests"], "Restore DeepFilter runtime")
    restore["with"]["key"] = restore["with"]["key"].replace("'build_deepfilter.ps1', ", "")


@pytest.mark.parametrize(
    ("mutate", "message"),
    _cases(
        (lambda jobs: jobs.pop("python"), "required gate job python is missing"),
        (lambda jobs: jobs["rust"].update(needs=["rust-tests"]), "rust must need exactly"),
        (lambda jobs: jobs["python"].pop("if"), "python must use if: always()"),
        (lambda jobs: jobs["python"].update(env={}), "does not check the result of static"),
        (lambda jobs: jobs["static"].update({"continue-on-error": True}), "must not set continue-on-error"),
        (lambda jobs: jobs.update(extra=copy.deepcopy(jobs["static"])), "extra is not part of a required gate"),
        (
            lambda jobs: _drop(jobs["pytest"], "Hydrate pinned CPU ONNX Runtime"),
            "pytest must hydrate",
        ),
        (
            lambda jobs: _set_step_run(
                jobs["rust-tests"], "Rust tests", "cargo test --locked -p mic_eq_core -- --skip other_test --exact"
            ),
            "may skip only seeded_control_and_dsp_loops_remain_finite_under_contention",
        ),
        (
            lambda jobs: _set_step_run(
                jobs["rust-tests"],
                "Rust tests",
                "cargo test --locked -p mic_eq_core -- --skip seeded_control_and_dsp_loops_remain_finite_under_contention",
            ),
            "(with --exact)",
        ),
        (
            lambda jobs: _drop(jobs["rust-tests"], "Build and verify the pinned DeepFilter runtime"),
            "missing required DeepFilter gate 'python/tools/fetch_release_assets.py'",
        ),
        (
            lambda jobs: _set_step_run(
                jobs["rust-tests"],
                "Build and verify the pinned DeepFilter runtime",
                "python python/tools/fetch_release_assets.py --only-cpu-runtime --force\n"
                "python python/tools/verify_release_assets.py",
            ),
            "missing required DeepFilter gate 'python/tools/fetch_release_assets.py'",
        ),
        (
            lambda jobs: _set_step_run(
                jobs["rust-tests"],
                "Build and verify the pinned DeepFilter runtime",
                "python python/tools/fetch_release_assets.py",
            ),
            "missing required DeepFilter gate 'python/tools/verify_release_assets.py'",
        ),
        (
            lambda jobs: _step_named(jobs["rust-tests"], "Build and verify the pinned DeepFilter runtime")
            .pop("env"),
            "missing required DeepFilter gate 'GH_TOKEN: ${{ github.token }}'",
        ),
        (
            lambda jobs: _move_to_end(jobs["rust-tests"], "Build and verify the pinned DeepFilter runtime"),
            "must run after the gate before it",
        ),
        (
            lambda jobs: _step_named(jobs["rust-tests"], "Rust tests").pop("env"),
            "missing required DeepFilter gate 'AUDIOFORGE_ENABLE_DEEPFILTER: 1'",
        ),
        (
            lambda jobs: _set_step_run(
                jobs["rust-tests"],
                "Rust tests",
                "cargo test --locked -p mic_eq_core -- --skip "
                "seeded_control_and_dsp_loops_remain_finite_under_contention --exact",
            ),
            "missing required DeepFilter gate '--nocapture'",
        ),
        (
            lambda jobs: _set_step_run(
                jobs["rust-tests"],
                "Rust tests",
                "cargo test --locked -p mic_eq_core -- --skip "
                "seeded_control_and_dsp_loops_remain_finite_under_contention --exact --nocapture",
            ),
            "Select-String",
        ),
        (
            lambda jobs: _drop(jobs["rust-tests"], "Restore DeepFilter runtime"),
            "missing required DeepFilter gate",
        ),
        (
            lambda jobs: _drop(jobs["static"], "Workflow security lint"),
            "missing required workflow lint gate",
        ),
        (_narrow_deepfilter_cache_key, "missing required DeepFilter gate"),
    ),
)
def test_ci_workflow_mutation_is_rejected(mutate, message):
    assert message in _ci_errors(mutate)


def test_ci_pytest_shard_lists_reject_renamed_duplicate_and_unmatched_files(
    tmp_path, monkeypatch
):
    workflow = _workflow("ci.yml")
    real = json.loads(check_workflows.PYTEST_SHARDS_PATH.read_text(encoding="utf-8"))
    last_listed = [path for files in real.values() for path in files][-1]
    first = next(iter(real))
    path = tmp_path / "pytest-shards.json"
    monkeypatch.setattr(check_workflows, "PYTEST_SHARDS_PATH", path)

    def errors_for(shards):
        path.write_text(json.dumps(shards), encoding="utf-8")
        errors: list[str] = []
        check_workflows._check_pytest_shards(workflow, errors)
        return "; ".join(errors)

    assert errors_for(real) == ""
    renamed = {**real, first: ["python/tests/test_renamed_away.py"]}
    assert "does not exist" in errors_for(renamed)
    assert "listed more than once" in errors_for({**real, first: [*real[first], last_listed]})
    assert "matrix shard must be" in errors_for({**real, "extra": ["python/tests/test_spectrum.py"]})
    workflow["jobs"]["linux-pytest"]["strategy"]["matrix"]["shard"].pop(0)
    assert "linux-pytest matrix shard must be" in errors_for(real)
    assert "ci.yml: pytest matrix" not in errors_for(real)
    assert "other than 'rest'" in errors_for({**real, "rest": ["python/tests/test_spectrum.py"]})


def test_release_workflow_binds_existing_tag_to_checked_out_commit():
    source = _workflow_text("release-package.yml")
    errors: list[str] = []

    check_workflows._check_required_gates("release-package.yml", source, errors)

    assert errors == []


@pytest.mark.parametrize("location", ["comment", "other-step", "disabled-step"])
def test_release_rust_tests_require_pythonpath_on_the_test_step(location):
    source = _workflow_text("release-package.yml")
    workflow = check_workflows.yaml.safe_load(source)
    steps = workflow["jobs"]["rust-tests"]["steps"]
    rust_tests = next(step for step in steps if step.get("name") == "Rust tests")
    pythonpath = rust_tests["env"].pop("PYTHONPATH")
    if location != "comment":
        steps.append({
            "run": "cargo test --locked -p mic_eq_core" if location == "disabled-step" else "echo ready",
            "env": {"PYTHONPATH": pythonpath},
            "if": location != "disabled-step",
        })
    source = check_workflows.yaml.safe_dump(workflow) + f"\n# PYTHONPATH: {pythonpath}\n"
    errors: list[str] = []

    check_workflows._check_required_gates("release-package.yml", source, errors)

    assert any("PYTHONPATH" in error for error in errors)


def test_release_candidate_can_be_validated_before_tagging():
    workflow = _workflow("release-package.yml")
    triggers = workflow.get("on", workflow.get(True))
    assert set(triggers) == {"workflow_dispatch"}
    jobs = workflow["jobs"]
    assert jobs["package-windows"]["outputs"]["source_revision"] == "${{ steps.meta.outputs.source_revision }}"
    steps = jobs["package-windows"]["steps"]
    binding = next(step for step in steps if step.get("name") == "Bind existing release tag to checked-out commit")
    assert binding["if"] == "inputs.release_tag != '' || github.ref_type == 'tag'"
    validation = jobs["validate-candidate"]["steps"]
    assert validation[0]["with"]["ref"] == "${{ needs.package-windows.outputs.source_revision }}"
    install_index = next(i for i, step in enumerate(validation) if step.get("name") == "Install pinned validation runtime")
    smoke_index = next(i for i, step in enumerate(validation) if step.get("name") == "Verify, extract, and smoke-test exact candidate")
    assert install_index < smoke_index
    assert "--require-hashes -r requirements/runtime.txt" in validation[install_index]["run"]


def _release_job_errors(mutate):
    workflow = _workflow("release-package.yml")
    mutate(workflow["jobs"])
    errors: list[str] = []
    check_workflows._check_release_jobs(workflow, errors)
    return "; ".join(errors)


def _drop_steps(job, predicate):
    job["steps"] = [step for step in job["steps"] if not predicate(step)]


def _runs(marker):
    return lambda step: marker in str(step.get("run", ""))


def _uses(action):
    return lambda step: str(step.get("uses", "")).startswith(action)


def _artifact(name):
    return lambda step: (step.get("with") or {}).get("name") == name


def _step_named(job, name):
    return next(step for step in job["steps"] if step.get("name") == name)


def _set_checkout_ref(job, ref):
    for step in job["steps"]:
        if _uses("actions/checkout@")(step):
            step["with"]["ref"] = ref


def _move_to_end(job, name):
    step = _step_named(job, name)
    job["steps"].remove(step)
    job["steps"].append(step)


def test_release_job_layout_is_current():
    assert _release_job_errors(lambda jobs: None) == ""


@pytest.mark.parametrize(
    ("job", "marker"),
    [
        (job, marker)
        for job, markers in check_workflows.RELEASE_JOB_GATES.items()
        for marker in markers
    ],
)
def test_release_gate_must_run_in_its_job(job, marker):
    errors = _release_job_errors(lambda jobs: _drop_steps(jobs[job], _runs(marker)))

    assert f"{job} must run {marker!r}" in errors


def test_release_gate_must_be_enabled_and_blocking():
    def disable(jobs):
        _step_named(jobs["static"], "Ruff")["if"] = False
        _step_named(jobs["pytest"], "Pytest")["continue-on-error"] = True

    errors = _release_job_errors(disable)

    assert "static must run '-m ruff check'" in errors
    assert "pytest must run '-m pytest'" in errors


def test_release_shell_text_is_not_a_gate():
    lines = ["echo python -m ruff check", "Write-Host cargo fmt --check"]

    assert not check_workflows._active_run_has_marker(lines, "-m ruff check")
    assert not check_workflows._active_run_has_marker(lines, "cargo fmt --check")
    assert check_workflows._active_run_has_marker(
        [r".\.venv\Scripts\python.exe -m ruff check python"], "-m ruff check"
    )


@pytest.mark.parametrize(
    ("mutate", "message"),
    _cases(
        (lambda jobs: jobs.pop("pytest"), "required release job pytest is missing"),
        (lambda jobs: jobs.pop("static"), "required release job static is missing"),
        (lambda jobs: jobs["pytest"].update(needs=["static"]), "pytest must need exactly package-windows"),
        (lambda jobs: jobs["rust-stress"].pop("needs"), "rust-stress must need exactly package-windows"),
        (
            lambda jobs: jobs["validate-candidate"].update(needs=["package-windows", "static"]),
            "validate-candidate must need exactly package-windows",
        ),
        (
            lambda jobs: jobs["pytest"].update({"if": "github.event_name == 'push'"}),
            "job pytest must be unconditional and blocking",
        ),
        (
            lambda jobs: jobs["rust-tests"].update({"continue-on-error": True}),
            "job rust-tests must be unconditional and blocking",
        ),
        (
            lambda jobs: _set_checkout_ref(jobs["pytest"], "${{ github.ref }}"),
            "pytest must check out ref ${{ needs.package-windows.outputs.source_revision }}",
        ),
        (
            lambda jobs: _set_checkout_ref(jobs["validate-candidate"], "${{ github.sha }}"),
            "validate-candidate must check out ref",
        ),
        (
            lambda jobs: _set_checkout_ref(jobs["static"], "${{ github.ref }}"),
            f"static must check out ref {check_workflows.RELEASE_SOURCE_REF}",
        ),
        (
            lambda jobs: _set_checkout_ref(jobs["package-windows"], "${{ github.ref }}"),
            f"package-windows must check out ref {check_workflows.RELEASE_SOURCE_REF}",
        ),
        (
            lambda jobs: _drop_steps(jobs["rust-tests"], _uses("actions/download-artifact@")),
            "rust-tests must download the audioforge-release-runtime artifact",
        ),
        (
            lambda jobs: _drop_steps(jobs["rust-stress"], _runs("verify_release_assets.py")),
            "rust-stress must verify the downloaded runtime assets",
        ),
        (
            lambda jobs: _step_named(jobs["pytest"], "Verify the packaged runtime files")["env"].clear(),
            "pytest must verify the downloaded runtime assets and the native module's SHA-256",
        ),
        (
            lambda jobs: _move_to_end(jobs["rust-tests"], "Verify the packaged runtime files"),
            "rust-tests must run 'cargo test --locked -p mic_eq_core' after verifying the runtime files",
        ),
        (
            lambda jobs: _move_to_end(jobs["pytest"], "Verify the packaged runtime files"),
            "pytest must run '-m pytest' after verifying the runtime files",
        ),
        (
            lambda jobs: _step_named(
                jobs["validate-candidate"], "Verify, extract, and smoke-test exact candidate"
            )["env"].clear(),
            "validate-candidate must compare the archive's native module",
        ),
        (
            lambda jobs: jobs["package-windows"]["outputs"].pop("native_sha256"),
            "package-windows must output the packaged native module's SHA-256",
        ),
        (
            lambda jobs: _drop_steps(jobs["package-windows"], _artifact("audioforge-release-runtime")),
            "package-windows must fetch the runtime assets, build the extension and the bundle",
        ),
        (
            lambda jobs: _move_to_end(
                jobs["package-windows"], "Download and verify pinned release runtime assets"
            ),
            "package-windows must fetch the runtime assets, build the extension and the bundle",
        ),
        (
            lambda jobs: _step_named(jobs["package-windows"], "Stage the packaged native module for the test jobs").update(
                run="exit 0"
            ),
            "package-windows must hash the native module packaged in dist/AudioForge",
        ),
        (
            lambda jobs: next(
                step for step in jobs["package-windows"]["steps"]
                if _artifact("audioforge-release-runtime")(step)
            )["with"].update(path="df.dll\npython/mic_eq/mic_eq_core*.pyd"),
            "artifact must contain models/silero_vad.onnx",
        ),
        (
            lambda jobs: jobs["package-windows"]["steps"].append(
                {"uses": "actions/cache@" + "a" * 40, "with": {"path": "target/deepfilter", "key": "k"}}
            ),
            "package-windows must not restore target/deepfilter from the Actions cache",
        ),
        (
            lambda jobs: jobs["package-windows"]["steps"].append(
                {"uses": "actions/cache@" + "a" * 40, "with": {"path": "target/release", "key": "k"}}
            ),
            "package-windows must not restore target/release from the Actions cache",
        ),
        (
            lambda jobs: jobs["package-windows"]["steps"].append(
                {"uses": "actions/cache/restore@" + "a" * 40, "with": {"path": "df.dll", "key": "k"}}
            ),
            "must not restore df.dll from the Actions cache",
        ),
        (
            lambda jobs: jobs["pytest"]["steps"].append(
                {"uses": "actions/cache/restore@" + "a" * 40, "with": {"path": "python/mic_eq/mic_eq_core*.pyd", "key": "k"}}
            ),
            "pytest must not restore python/mic_eq/mic_eq_core*.pyd from the Actions cache",
        ),
        (
            lambda jobs: jobs["pytest"]["strategy"]["matrix"].update(shard=["rest"]),
            "release-package.yml: pytest matrix shard must be",
        ),
        (
            lambda jobs: _step_named(jobs["pytest"], "Pytest").update(run="python -m pytest python/tests -q"),
            "pytest must run the files in pytest-shards.json",
        ),
        (
            lambda jobs: _step_named(jobs["rust-tests"], "Rust tests")["env"].pop(
                "AUDIOFORGE_ENABLE_DEEPFILTER"
            ),
            "missing required DeepFilter gate 'AUDIOFORGE_ENABLE_DEEPFILTER: 1'",
        ),
        (
            lambda jobs: _set_step_run(
                jobs["rust-tests"],
                "Rust tests",
                "cargo test --locked -p mic_eq_core -- --skip "
                "seeded_control_and_dsp_loops_remain_finite_under_contention --exact",
            ),
            "missing required DeepFilter gate '--nocapture'",
        ),
        (
            lambda jobs: _set_step_run(
                jobs["rust-tests"],
                "Rust tests",
                "cargo test --locked -p mic_eq_core -- --skip "
                "seeded_control_and_dsp_loops_remain_finite_under_contention --exact --nocapture",
            ),
            "Select-String",
        ),
        (
            lambda jobs: _step_named(jobs["rust-tests"], "Rust tests").update({"if": False}),
            "missing required DeepFilter gate 'cargo test --locked -p mic_eq_core'",
        ),
    ),
)
def test_release_job_mutation_is_rejected(mutate, message):
    assert message in _release_job_errors(mutate)


def test_release_job_layout_is_part_of_the_release_gate_check():
    workflow = _workflow("release-package.yml")
    _drop_steps(workflow["jobs"]["static"], _runs("-m ruff check"))
    errors: list[str] = []

    check_workflows._check_required_gates(
        "release-package.yml", check_workflows.yaml.safe_dump(workflow), errors
    )

    assert "release-package.yml: static must run '-m ruff check'" in errors


@pytest.mark.parametrize(
    ("workflow", "old", "new", "expected"),
    [
        (
            name,
            "ref: refs/tags/${{ inputs.release_tag }}",
            "ref: ${{ inputs.release_tag }}",
            "must use refs/tags/",
        )
        for name in (
            "release-promote.yml",
            "release-hardware-qualify.yml",
            "release-hardware-qualify-linux.yml",
            "release-hardware-matrix.yml",
        )
    ]
    + [
        (
            name,
            "git rev-parse HEAD).Trim() -ne",
            "git rev-parse HEAD).Trim() -eq",
            "HEAD is the tag commit",
        )
        for name in (
            "release-promote.yml",
            "release-hardware-qualify.yml",
            "release-hardware-matrix.yml",
        )
    ]
    + [
        (
            "release-hardware-qualify-linux.yml",
            "[[ $(git rev-parse HEAD) != ",
            "[[ $(git rev-parse HEAD) == ",
            "HEAD is the tag commit",
        )
    ],
)
def test_tag_checkout_must_use_tag_ref_and_assert_head_is_the_tag_commit(
    workflow, old, new, expected
):
    source = _workflow_text(workflow)
    assert old in source
    errors: list[str] = []

    check_workflows._check_tag_checkouts(
        workflow, check_workflows.yaml.safe_load(source), errors
    )
    assert errors == []

    check_workflows._check_tag_checkouts(
        workflow, check_workflows.yaml.safe_load(source.replace(old, new)), errors
    )
    # One error for each job that checks the tag out; the edit reaches all of them.
    assert len(errors) == source.count(old) and all(expected in error for error in errors)


def test_workflow_checker_rejects_privileged_triggers_and_run_interpolation():
    errors: list[str] = []
    document = {
        True: {"pull_request_target": {}, "workflow_dispatch": {}},
        "jobs": {
            "build": {
                "runs-on": "windows-latest",
                "steps": [
                    {"run": "echo ${{ inputs.release_tag }}"},
                    {"run": "echo ${{ steps.meta.outputs.tag }} ${{ needs.a-b.outputs.c }}"},
                    {"run": "echo ${{ steps.a.outputs.b || inputs.release_tag }}"},
                    {"run": "echo ${{ env.FROM_INPUT }} ${{ github.event.head_commit.message }}"},
                ],
            }
        },
    }

    check_workflows._check_triggers_and_expressions("x.yml", document, errors)

    assert errors == [
        "x.yml: trigger pull_request_target is not allowed",
        "x.yml: run text must not interpolate 'inputs.release_tag'; pass it through env",
        "x.yml: run text must not interpolate 'steps.a.outputs.b || inputs.release_tag'; "
        "pass it through env",
        "x.yml: run text must not interpolate 'env.FROM_INPUT'; pass it through env",
        "x.yml: run text must not interpolate 'github.event.head_commit.message'; "
        "pass it through env",
    ]


def test_workflow_checker_limits_self_hosted_runners_to_manual_dispatch():
    document = {
        True: {"pull_request": {}},
        "jobs": {"hw": {"runs-on": ["self-hosted", "windows"], "steps": []}},
    }
    errors: list[str] = []

    check_workflows._check_triggers_and_expressions("x.yml", document, errors)

    assert errors == ["x.yml: a self-hosted runner may be used only by workflow_dispatch"]


@pytest.mark.parametrize(
    "setup",
    [
        "uses: actions/setup-python@v7\n  with:\n    python-version: 3.12\n",
        "uses: actions/setup-python@v7\n  with:\n    python-version-file: .python-version\n",
    ],
)
def test_workflow_checker_reads_unquoted_and_missing_python_versions(setup):
    errors: list[str] = []

    check_workflows._check_python_runtime("ci.yml", f"- {setup}", errors)

    assert errors


def test_workflow_checker_rejects_legacy_python_pin():
    errors: list[str] = []

    check_workflows._check_python_runtime(
        "ci.yml",
        'python-version: "3.12.10"\n',
        errors,
    )

    assert any("must pin CPython 3.13.17" in error for error in errors)


def test_dependabot_checker_rejects_routine_version_updates(monkeypatch, tmp_path):
    path = tmp_path / "dependabot.yml"
    path.write_text(
        """version: 2
updates:
  - package-ecosystem: pip
    allow:
      - dependency-name: "*"
        update-types: ["version-update:semver-patch"]
    groups:
      python-lock:
        patterns: ["*"]
  - package-ecosystem: cargo
    allow:
      - dependency-name: "*"
        update-types: ["version-update:semver-patch"]
    groups:
      rust-lock:
        patterns: ["*"]
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(check_workflows, "DEPENDABOT_PATH", path)
    errors: list[str] = []

    check_workflows._check_dependabot(errors)

    assert errors == [
        "dependabot.yml: pip routine version updates must be disabled",
        "dependabot.yml: pip must not define routine update groups",
        "dependabot.yml: cargo routine version updates must be disabled",
        "dependabot.yml: cargo must not define routine update groups",
    ]


def _replace(old, new="true", count=-1):
    return lambda source: source.replace(old, new, count)


def _append(text):
    return lambda source: source + text


@pytest.mark.parametrize(
    ("workflow", "edit", "expected"),
    [
        pytest.param(
            "release-package.yml", _append("\n--allow-dirty\n"),
            "must fail closed on dirty source trees", id="package-dirty-source-override",
        ),
        *(
            pytest.param("release-promote.yml", _replace(needle), needle, id=f"promote-requires-{name}")
            for name, needle in (
                ("dispatch-event", '$run.event -ne "workflow_dispatch"'),
                ("annotated-tag", "git cat-file -t $tagRef"),
                ("static-job", "Static checks and audits"),
                ("build-job", "Build Windows release package"),
                ("rust-tests-job", "Rust tests and lint"),
                ("rust-stress-job", "Rust contention stress (release mode)"),
                ("validate-job", "Validate the exact archived candidate"),
                ("pytest-shards", "pytest ($_)"),
                ("job-conclusion", '$job.conclusion -ne "success"'),
                ("tag-recheck", "$currentCommit -ne $env:TAG_COMMIT"),
            )
        ),
        pytest.param(
            "release-promote.yml", _append("\ngh release upload --clobber\n"),
            "must not overwrite published release assets", id="promote-asset-clobbering",
        ),
        pytest.param(
            "release-promote.yml",
            _replace(
                "python python/tools/package_smoke.py --dist $extract",
                "# python python/tools/package_smoke.py --dist $extract",
                1,
            ),
            "package_smoke.py --dist", id="promote-package-smoke-commented-out",
        ),
        pytest.param(
            "release-promote.yml",
            _replace("--require-source-distribution", "--removed-source-distribution-gate"),
            "--require-source-distribution", id="promote-source-distribution-gate-removed",
        ),
        *(
            pytest.param(
                workflow,
                _replace("git rev-list -n 1 $env:RELEASE_TAG --", "git rev-list -n 1 -- $env:RELEASE_TAG"),
                "git rev-list", id=f"tag-after-path-separator-{workflow}",
            )
            for workflow in ("release-hardware-qualify.yml", "release-hardware-matrix.yml", "release-promote.yml")
        ),
        *(
            pytest.param(
                "release-hardware-qualify.yml",
                # A replacement that keeps the YAML valid: the gates are read from the parsed steps.
                _replace(required, "REMOVED: removed" if ": " in required else "removed", 1),
                required, id=f"hardware-harness-{name}",
            )
            for name, required in (
                ("pythonpath", "PYTHONPATH: ${{ github.workspace }}/python"),
                ("vad-model", "VAD_MODEL_PATH: ${{ steps.candidate.outputs.vad_model }}"),
                ("candidate-folder", "${{ runner.temp }}/audioforge-release-candidate"),
                ("report-path", "${{ runner.temp }}/release-hardware-qualification.json"),
            )
        ),
    ],
)
def test_required_gate_text_edits_are_rejected(workflow, edit, expected):
    path = check_workflows.WORKFLOW_DIR / workflow
    source = path.read_text(encoding="utf-8")
    edited = edit(source)
    assert edited != source
    errors: list[str] = []

    check_workflows._check_required_gates(path.name, edited, errors)

    assert any(expected in error for error in errors)


def test_promotion_keeps_package_gates_without_hardware_runner():
    path = check_workflows.WORKFLOW_DIR / "release-promote.yml"
    source = path.read_text(encoding="utf-8")
    errors: list[str] = []
    check_workflows._check_required_gates(path.name, source, errors)
    assert errors == []
    assert "hardware_matrix_run_id" not in source
    assert "self-hosted" not in source
    assert "--require-hashes -r requirements/runtime.txt" in source
    assert "environment: release" in source


@pytest.mark.parametrize("command", ["build", "test", "clippy", "run"])
def test_cargo_commands_must_pass_locked(command):
    def errors_for(line):
        document = {"jobs": {"j": {"steps": [{"run": line}]}}}
        errors: list[str] = []
        check_workflows._check_cargo_locked("x.yml", document, errors)
        return errors

    assert len(errors_for(f"cargo {command} -p mic_eq_core")) == 1
    assert errors_for(f"cargo {command} --locked -p mic_eq_core") == []
    assert len(errors_for(f"cargo {command} -p mic_eq_core -- --locked")) == 1


def test_promotion_binds_portable_and_msi_to_the_candidate_run():
    path = check_workflows.WORKFLOW_DIR / "release-promote.yml"
    document = check_workflows.yaml.safe_load(path.read_text(encoding="utf-8"))
    document = {"jobs": {"verify-candidate": document["jobs"]["verify-candidate"]}}
    prefix = "python python/tools/release_provenance.py verify"
    script = "\n".join(
        step["run"]
        for step in check_workflows._active_steps(document)
        if isinstance(step.get("run"), str)
    )
    commands = [part.split("if ($LASTEXITCODE", 1)[0] for part in script.split(prefix)[1:]]

    assert len(commands) == 2
    for command in commands:
        assert (
            '--expected-producer "Release package" $env:CANDIDATE_RUN_ID '
            "$env:CANDIDATE_RUN_ATTEMPT"
        ) in command
        assert "--expected-commit" in command
        assert "--require-source-distribution" in command
        assert "--native-attestation" in command
    assert "--expected-archive-sha256" in commands[0]
    assert "--report validation/release-qualification.json" in commands[0]
    assert "--expected-archive-sha256" not in commands[1]
    assert "--report" not in commands[1]


def test_promotion_binds_the_linux_tarball_and_appimage_to_the_candidate_run_and_tag():
    path = check_workflows.WORKFLOW_DIR / "release-promote.yml"
    job = check_workflows.yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]["verify-linux-candidate"]
    script = "\n".join(step["run"] for step in job["steps"] if isinstance(step.get("run"), str))
    command = script.split("python python/tools/release_provenance.py verify", 1)[1]

    assert '--expected-producer "Release package" "$CANDIDATE_RUN_ID" "$CANDIDATE_RUN_ATTEMPT"' in command
    assert '--expected-commit "$TAG_COMMIT"' in command
    assert "--require-source-distribution" in command
    assert "--native-attestation" in command
    assert f"--baseline {check_workflows.RELEASE_LINUX_PATH_BASELINE}" in command
    # Each archive is verified against the bundle extracted from that archive, and the
    # two manifests must list the same files.
    assert 'verify "$tarball_root/AudioForge-$RELEASE_TAG-linux-x86_64/AudioForge" "$tarball"' in script
    assert 'verify "$appimage_root/squashfs-root/usr/lib/audioforge" "$appimage"' in script
    assert 'tarball["files"] != appimage["files"]' in script


@pytest.mark.parametrize(
    ("is_draft", "should_update"), [(True, True), (False, False)]
)
def test_promotion_refreshes_release_metadata_only_while_draft(
    tmp_path, is_draft, should_update
):
    shell = shutil.which("pwsh")
    if shell is None:
        pytest.skip("PowerShell is required for the Windows promotion workflow")
    source = (check_workflows.WORKFLOW_DIR / "release-promote.yml").read_text()
    start = source.index("          $releaseJson = gh release view")
    end = source.index("          function Get-ReleaseAssets", start)
    script = source[start:end]
    notes = tmp_path / "release-notes.md"
    notes.write_text("# AudioForge 1.13.0\n\nSelected notes.\n", encoding="utf-8")
    setup = f'''
$ErrorActionPreference = 'Stop'
$version = '1.13.0'
$expectedPrerelease = $false
$notesPath = '{notes.as_posix()}'
$env:RELEASE_TAG = 'v1.13.0'
$env:GITHUB_REPOSITORY = 'example/audio-forge'
$script:editArgs = @()
function gh {{
  if ($args[1] -eq 'view') {{
    $global:LASTEXITCODE = 0
    return '{{"isDraft":{str(is_draft).lower()},"isPrerelease":false,"assets":[]}}'
  }}
  if ($args[1] -eq 'edit') {{
    $script:editArgs = @($args)
    $global:LASTEXITCODE = 0
  }}
}}
'''
    expected_update = "$true" if should_update else "$false"
    assertions = f'''
$hasExpectedMetadata =
  $script:editArgs -contains '--title' -and
  $script:editArgs -contains 'AudioForge 1.13.0' -and
  $script:editArgs -contains '--notes-file' -and
  $script:editArgs -contains $notesPath
if ($hasExpectedMetadata -ne {expected_update}) {{ exit 1 }}
'''
    result = subprocess.run(
        [
            shell,
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            setup + script + assertions,
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_promotion_rejects_extra_and_case_mismatched_asset_names():
    shell = shutil.which("pwsh")
    if shell is None:
        pytest.skip("PowerShell is required for the Windows promotion workflow")
    source = (check_workflows.WORKFLOW_DIR / "release-promote.yml").read_text()
    start = source.find("          function Assert-ReleaseAssetNames")
    assert start >= 0, "promotion must enforce exact release asset names"
    end = source.index("          function Assert-AssetMatches", start)
    helper = source[start:end]
    assertions = r'''
$expected = @('AudioForge.7z')
$matching = [pscustomobject]@{ assets = @([pscustomobject]@{ name = 'AudioForge.7z' }) }
$partial = [pscustomobject]@{ assets = @() }
$extra = [pscustomobject]@{ assets = @(
  [pscustomobject]@{ name = 'AudioForge.7z' },
  [pscustomobject]@{ name = 'unexpected.txt' }
) }
$caseMismatch = [pscustomobject]@{ assets = @([pscustomobject]@{ name = 'audioforge.7z' }) }
Assert-ReleaseAssetNames $matching $expected
Assert-ReleaseAssetNames $partial $expected -AllowMissing
foreach ($release in @($extra, $caseMismatch)) {
  $rejected = $false
  try { Assert-ReleaseAssetNames $release $expected -AllowMissing }
  catch { $rejected = $true }
  if (-not $rejected) { exit 1 }
}
$rejected = $false
try { Assert-ReleaseAssetNames $partial $expected }
catch { $rejected = $true }
if (-not $rejected) { exit 1 }
'''
    result = subprocess.run(
        [
            shell,
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            helper + assertions,
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_promotion_checks_asset_names_before_publishing():
    source = (check_workflows.WORKFLOW_DIR / "release-promote.yml").read_text()

    allow_missing = source.index(
        "Assert-ReleaseAssetNames $release $expectedAssetNames -AllowMissing"
    )
    upload = source.index("gh release upload $env:RELEASE_TAG")
    exact_set = source.index(
        "Assert-ReleaseAssetNames $release $expectedAssetNames", allow_missing + 1
    )
    publish = source.index(
        "gh release edit $env:RELEASE_TAG --repo $env:GITHUB_REPOSITORY --draft=false"
    )
    assert allow_missing < upload < exact_set < publish


@pytest.mark.parametrize("digest", ["matching", "sha256:" + "0" * 64, ""])
def test_promotion_preflight_checks_digest_without_downloading(tmp_path, digest):
    shell = shutil.which("pwsh")
    if shell is None:
        pytest.skip("PowerShell is required for the Windows promotion workflow")
    source = (check_workflows.WORKFLOW_DIR / "release-promote.yml").read_text()
    script = source[source.index("          $toUpload = @()"):]
    script = script[:script.index("          if ($toUpload.Count -gt 0)")]
    asset = tmp_path / "asset.7z"
    asset.write_bytes(b"verified candidate")
    if digest == "matching":
        digest = "sha256:" + hashlib.sha256(asset.read_bytes()).hexdigest()
    setup = """
$ErrorActionPreference = 'Stop'
$assetPaths = @($env:TEST_ASSET)
$remoteAssets = @{ 'asset.7z' = @{ digest = $env:TEST_DIGEST } }
function gh { throw 'Preflight must not download assets' }
"""
    result = subprocess.run(
        [shell, "-NoProfile", "-NonInteractive", "-Command", setup + script],
        env={**os.environ, "TEST_ASSET": str(asset), "TEST_DIGEST": digest},
        capture_output=True, text=True,
    )
    expected = "sha256:" + hashlib.sha256(asset.read_bytes()).hexdigest()
    assert (result.returncode == 0) == (digest == expected), result.stderr


def test_workflow_gate_parser_excludes_disabled_and_non_blocking_steps():
    document = {
        "jobs": {
            "job": {
                "steps": [
                    {"run": "python enabled.py"},
                    {"if": False, "run": "python disabled.py"},
                    {"continue-on-error": True, "run": "python tolerated.py"},
                    {
                        "continue-on-error": "${{ true }}",
                        "run": "python expression-tolerated.py",
                    },
                    {
                        "continue-on-error": "${{true}}",
                        "run": "python compact-expression-tolerated.py",
                    },
                    {
                        "if": "${{false}}",
                        "run": "python compact-expression-disabled.py",
                    },
                    {"run": "# python comment.py\npython active.py"},
                ],
            },
            "disabled-job": {
                "if": "${{ false }}",
                "steps": [{"run": "python disabled-job.py"}],
            },
            "tolerated-job": {
                "continue-on-error": "${{ true }}",
                "steps": [{"run": "python tolerated-job.py"}],
            },
        }
    }

    active = check_workflows._active_run_source(document)

    assert "enabled.py" in active
    assert "active.py" in active
    assert "disabled.py" not in active
    assert "tolerated.py" not in active
    assert "expression-tolerated.py" not in active
    assert "compact-expression-tolerated.py" not in active
    assert "compact-expression-disabled.py" not in active
    assert "disabled-job.py" not in active
    assert "tolerated-job.py" not in active
    assert "comment.py" not in active


def test_workflow_gate_parser_excludes_disabled_and_non_blocking_actions():
    document = {
        "jobs": {
            "active": {
                "steps": [
                    {"uses": "actions/download-artifact@" + "a" * 40},
                    {"if": False, "uses": "actions/checkout@" + "b" * 40},
                    {
                        "continue-on-error": "${{true}}",
                        "uses": "actions/upload-artifact@" + "c" * 40,
                    },
                ]
            },
            "disabled-job": {
                "if": "${{false}}",
                "steps": [{"uses": "actions/download-artifact@" + "d" * 40}],
            },
        }
    }

    active = check_workflows._active_uses(document)

    assert active == ["actions/download-artifact@" + "a" * 40]


def test_semgrep_gate_uses_rule_default_severity_when_result_omits_level(
    tmp_path,
):
    sarif = tmp_path / "results.sarif"
    sarif.write_text(
        json.dumps(
            {
                "runs": [
                    {
                        "tool": {
                            "driver": {
                                "rules": [
                                    {
                                        "id": "error-rule",
                                        "defaultConfiguration": {"level": "error"},
                                    },
                                    {
                                        "id": "warning-rule",
                                        "defaultConfiguration": {"level": "warning"},
                                    },
                                    {
                                        "id": "note-rule",
                                        "defaultConfiguration": {"level": "note"},
                                    },
                                ]
                            }
                        },
                        "results": [
                            {"ruleId": "error-rule"},
                            {"ruleId": "warning-rule"},
                            {"ruleId": "note-rule"},
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    assert run_semgrep._blocking_findings(sarif) == ["error-rule", "warning-rule"]


def test_semgrep_blocking_findings_honor_only_in_source_suppressions(tmp_path):
    sarif = tmp_path / "results.sarif"
    sarif.write_text(
        json.dumps(
            {
                "runs": [
                    {
                        "tool": {"driver": {"rules": []}},
                        "results": [
                            {
                                "ruleId": "in-source-error",
                                "level": "error",
                                "suppressions": [{"kind": "inSource"}],
                            },
                            {
                                "ruleId": "external-error",
                                "level": "error",
                                "suppressions": [{"kind": "external"}],
                            },
                            {
                                "ruleId": "rejected-error",
                                "level": "error",
                                "suppressions": [
                                    {"kind": "inSource", "status": "rejected"}
                                ],
                            },
                            {
                                "ruleId": "under-review-error",
                                "level": "error",
                                "suppressions": [
                                    {"kind": "inSource", "status": "underReview"}
                                ],
                            },
                            {"ruleId": "active-error", "level": "error"},
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    assert run_semgrep._blocking_findings(sarif) == [
        "external-error",
        "rejected-error",
        "under-review-error",
        "active-error",
    ]


def test_semgrep_output_path_creates_parent_and_removes_stale_file(tmp_path):
    sarif = tmp_path / "nested" / "results.sarif"
    sarif.parent.mkdir()
    sarif.write_text("stale", encoding="utf-8")

    prepared = run_semgrep._prepare_sarif_path(sarif)

    assert prepared == sarif.resolve()
    assert prepared.parent.is_dir()
    assert not prepared.exists()


def test_semgrep_scan_includes_untracked_source_and_excludes_generated_reports(
    tmp_path,
    monkeypatch,
):
    rulesets = tmp_path / "semgrep-rulesets.txt"
    rulesets.write_text("p/default\n", encoding="utf-8")
    monkeypatch.setattr(run_semgrep, "RULESET_FILE", rulesets)
    monkeypatch.setattr(run_semgrep, "_semgrep_executable", lambda: "semgrep")

    command = run_semgrep._scan_command(tmp_path / "results.sarif")

    assert "--no-git-ignore" in command
    exclusions = [
        value.removeprefix("--exclude=")
        for value in command
        if value.startswith("--exclude=")
    ]
    assert "*.sarif" in exclusions
    assert "models" in exclusions
    assert ".venv*" in exclusions
    assert ".venv" not in exclusions
    for secret_pattern in (".env", ".env.*", "credentials.*", "secrets.*"):
        assert secret_pattern in exclusions
    for temp_pattern in (".tmp*", ".pytest-tmp*", "IGNORE*"):
        assert temp_pattern in exclusions


def test_semgrep_publishes_windows_file_uris_without_changing_findings(
    tmp_path, monkeypatch,
):
    source_uri = r"D:\\a\\audio-forge\\audio-forge\\python\\tools\\example.py"
    trace_uri = r"C:\work space\café#100%.py"
    payload = {
        "version": "2.1.0",
        "runs": [{
            "tool": {"driver": {"name": "Semgrep"}},
            "results": [{
                "ruleId": "example-rule",
                "level": "note",
                "message": {"text": source_uri},
                "locations": [{"physicalLocation": {
                    "artifactLocation": {"uri": source_uri, "uriBaseId": "%SRCROOT%"},
                    "region": {"startLine": 42},
                }}],
                "relatedLocations": [{"physicalLocation": {
                    "artifactLocation": {"uri": trace_uri},
                }}],
                "partialFingerprints": {"matchBasedId/v1": "original-fingerprint"},
                "suppressions": [{"kind": "external", "status": "accepted"}],
            }],
            "artifacts": [
                {"location": {"uri": r"\\server\share\source file.py"}},
                {"location": {"uri": "file:///D:/already%20encoded.py"}},
                {"location": {"uri": "https://example.com/source.py"}},
                {"location": {"uri": "python/relative.py"}},
                {"location": {"uri": "/home/runner/work/source file.py"}},
            ],
        }],
    }
    output = tmp_path / "published.sarif"
    monkeypatch.setattr(run_semgrep, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(run_semgrep, "_scan_command", lambda path: ["semgrep"])
    monkeypatch.setattr(sys, "argv", ["run_semgrep.py", "--sarif", str(output)])

    def scan(command, *, cwd, env, check):
        assert cwd == tmp_path
        (cwd / ".semgrep-results.sarif").write_text(json.dumps(payload), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(run_semgrep.subprocess, "run", scan)
    assert run_semgrep.main() == 0
    result = payload["runs"][0]["results"][0]
    result["locations"][0]["physicalLocation"]["artifactLocation"]["uri"] = (
        "file:///D:/a/audio-forge/audio-forge/python/tools/example.py"
    )
    result["relatedLocations"][0]["physicalLocation"]["artifactLocation"]["uri"] = (
        "file:///C:/work%20space/caf%C3%A9%23100%25.py"
    )
    payload["runs"][0]["artifacts"][0]["location"]["uri"] = (
        "file://server/share/source%20file.py"
    )
    payload["runs"][0]["artifacts"][4]["location"]["uri"] = (
        "file:///home/runner/work/source%20file.py"
    )
    assert json.loads(output.read_text(encoding="utf-8")) == payload
    assert not (tmp_path / ".semgrep-results.sarif").exists()


def test_semgrep_publishes_only_findings_not_suppressed_in_source(
    tmp_path, monkeypatch,
):
    results = [
        {"ruleId": "accepted", "suppressions": [{"kind": "inSource", "status": "accepted"}]},
        {"ruleId": "implicit", "suppressions": [{"kind": "inSource"}]},
        {"ruleId": "rejected", "suppressions": [{"kind": "inSource", "status": "rejected"}]},
        {"ruleId": "external", "suppressions": [{"kind": "external"}]},
        {"ruleId": "active"},
    ]
    output = tmp_path / "published.sarif"
    monkeypatch.setattr(run_semgrep, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(run_semgrep, "_scan_command", lambda path: ["semgrep"])
    monkeypatch.setattr(sys, "argv", ["run_semgrep.py", "--sarif", str(output)])

    def scan(command, *, cwd, env, check):
        (cwd / ".semgrep-results.sarif").write_text(
            json.dumps({"runs": [{"results": results}]}), encoding="utf-8"
        )
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(run_semgrep.subprocess, "run", scan)
    assert run_semgrep.main() == 0
    published = json.loads(output.read_text(encoding="utf-8"))["runs"][0]["results"]
    assert [result["ruleId"] for result in published] == ["rejected", "external", "active"]


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        ({"ruleId": "r", "level": "error"}, 1),
        ({"ruleId": "r", "level": "warning"}, 1),
        ({"ruleId": "r", "level": "note"}, 0),
        (
            {
                "ruleId": "r",
                "level": "warning",
                "suppressions": [{"kind": "inSource"}],
            },
            0,
        ),
    ],
)
def test_semgrep_exit_code_fails_on_unsuppressed_errors_and_warnings(
    tmp_path, monkeypatch, result, expected,
):
    monkeypatch.setattr(run_semgrep, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(run_semgrep, "_scan_command", lambda path: ["semgrep"])
    monkeypatch.setattr(
        sys, "argv", ["run_semgrep.py", "--sarif", str(tmp_path / "out.sarif")]
    )

    def scan(command, *, cwd, env, check):
        (cwd / ".semgrep-results.sarif").write_text(
            json.dumps({"runs": [{"results": [result]}]}), encoding="utf-8"
        )
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(run_semgrep.subprocess, "run", scan)
    assert run_semgrep.main() == expected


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
    from mic_eq.app_logging import configure_app_logging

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
        (OPENSSL_PAYLOAD_FILES, "excluded OpenSSL payload"),
        (
            ("_internal/PySide6/avcodec-61.dll", "_internal/PySide6/plugins/multimedia/ffmpegmediaplugin.dll"),
            "unused Qt FFmpeg payload",
        ),
    ],
    ids=["foreign-python-abi-extension", "directml-payload", "directml-notice", "openssl-payload", "qt-ffmpeg-payload"],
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


def test_prune_bundle_removes_excluded_openssl_payload(tmp_path):
    bundle = tmp_path / "AudioForge"
    for relative_path in OPENSSL_PAYLOAD_FILES:
        _write_bundle_file(bundle, relative_path)

    removed = prune_bundle.prune_bundle(bundle)

    _assert_pruned(bundle, removed, OPENSSL_PAYLOAD_FILES)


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
    assert not (bundle / QT_PLUGINS / "tls").exists()
    assert all((bundle / relative_path).is_file() for relative_path in KEPT_PAYLOAD_FILES)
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
    (tmp_path / ".github" / "workflows").mkdir(parents=True)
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
    (tmp_path / ".github" / "workflows" / "release-package.yml").write_text(
        ").fallback_release_tag\n",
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


def _step_with(jobs, job, needle):
    return next(step for step in jobs[job]["steps"] if check_workflows._step_has(step, needle))


DISPATCH_JOBS = [
    ("release-promote.yml", "verify-candidate"),
    ("release-promote.yml", "verify-linux-candidate"),
    ("release-promote.yml", "publish-release"),
    ("release-hardware-qualify.yml", "qualify-hardware"),
    ("release-hardware-qualify-linux.yml", "qualify-hardware"),
    ("release-hardware-matrix.yml", "assemble"),
]
# (workflow, job, a needle that identifies one of the job's gate steps)
GATE_STEPS = [
    ("release-promote.yml", "verify-candidate", "git cat-file -t $tagRef"),
    ("release-promote.yml", "verify-candidate", "release_provenance.py verify"),
    ("release-promote.yml", "verify-candidate", "package_smoke.py --dist"),
    ("release-promote.yml", "verify-candidate", "-evidence.7z"),
    ("release-promote.yml", "verify-candidate", "Get-ChildItem -LiteralPath candidate"),
    ("release-promote.yml", "verify-candidate", "msi_smoke.py"),
    ("release-promote.yml", "verify-candidate", "actions/upload-artifact@"),
    ("release-promote.yml", "publish-release", "ASSET_HASHES:"),
    ("release-promote.yml", "publish-release", "gh release upload"),
    ("release-hardware-qualify.yml", "qualify-hardware", "release_provenance.py verify"),
    ("release-hardware-qualify.yml", "qualify-hardware", "evaluate_hardware_validation.py"),
    ("release-promote.yml", "verify-linux-candidate", "release_provenance.py verify"),
    ("release-hardware-qualify-linux.yml", "qualify-hardware", "release_provenance.py verify"),
    ("release-hardware-qualify-linux.yml", "qualify-hardware", "evaluate_hardware_validation.py"),
    ("release-hardware-matrix.yml", "assemble", "gh run download"),
    ("release-hardware-matrix.yml", "assemble", "evaluate_hardware_matrix.py"),
]


def test_dispatch_workflows_pass_the_gate_check_as_committed():
    for name in {workflow for workflow, _job in DISPATCH_JOBS}:
        assert _gate_errors(name, lambda jobs: None) == ""


@pytest.mark.parametrize(("workflow", "job"), DISPATCH_JOBS)
@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda steps: steps.append(steps.pop(0)), "must authorize the dispatch"),
        (lambda steps: steps.pop(0), "must authorize the dispatch"),
        (
            lambda steps: steps.insert(0, {"uses": "actions/checkout@" + "a" * 40}),
            "must authorize the dispatch",
        ),
        (
            lambda steps: steps[0].update(uses="./.github/actions/authorize-dispatch"),
            "must authorize the dispatch",
        ),
        (
            lambda steps: steps[0].update(uses="$/.github/actions/other"),
            "must authorize the dispatch",
        ),
        (lambda steps: steps[0].update({"if": False}), "unconditional and blocking"),
        (
            lambda steps: steps[0].update({"if": "github.event_name == 'workflow_dispatch'"}),
            "unconditional and blocking",
        ),
        (lambda steps: steps[0].update({"continue-on-error": True}), "unconditional and blocking"),
    ],
)
def test_dispatch_authorization_is_the_first_unconditional_step(workflow, job, mutate, message):
    assert message in _gate_errors(workflow, lambda jobs: mutate(jobs[job]["steps"]))


def _authorization_action_errors(tmp_path, action) -> list[str]:
    path = tmp_path / "action.yml"
    path.write_text(check_workflows.yaml.safe_dump(action), encoding="utf-8")
    errors: list[str] = []
    check_workflows._check_authorization_action(errors, path)
    return errors


def _mutated_action_errors(tmp_path, mutate) -> list[str]:
    action = check_workflows.yaml.safe_load(
        check_workflows.AUTHORIZE_ACTION_PATH.read_text(encoding="utf-8")
    )
    mutate(action["runs"]["steps"])
    return _authorization_action_errors(tmp_path, action)


def test_the_shared_authorization_action_passes_the_check_as_committed():
    errors: list[str] = []
    check_workflows._check_authorization_action(errors)
    assert errors == []


@pytest.mark.parametrize("step", [0, 1])
@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda step: step.update(
                run=step["run"]
                .replace('"admin", "maintain"', '"admin", "maintain", "write"')
                .replace("admin|maintain)", "admin|maintain|write)")
            ),
            "must authorize the dispatch",
        ),
        (
            lambda step: step.update(run=step["run"].replace("refs/heads/master", "refs/heads/dev")),
            "must authorize the dispatch",
        ),
        (
            lambda step: step["env"].update(DISPATCHER="${{ github.actor }}"),
            "must authorize the dispatch",
        ),
        (lambda step: step.update({"if": "true"}), "exactly that condition"),
        (lambda step: step.update({"continue-on-error": True}), "exactly that condition"),
        (
            lambda step: step.update(run="\n".join(f"# {line}" for line in step["run"].splitlines())),
            "must authorize the dispatch",
        ),
        (
            lambda step: step.update(run=step["run"] + "\necho ${{ github.actor }}"),
            "must not interpolate",
        ),
    ],
)
def test_the_shared_authorization_action_keeps_the_refusal_in_both_shells(
    tmp_path, step, mutate, message
):
    errors = _mutated_action_errors(tmp_path, lambda steps: mutate(steps[step]))
    assert any(message in error for error in errors)


def test_the_shared_authorization_action_must_cover_both_shell_families(tmp_path):
    errors = _mutated_action_errors(tmp_path, lambda steps: steps.pop())
    assert any("exactly the 2 authorization steps" in error for error in errors)
    errors = _authorization_action_errors(tmp_path, {"runs": {"using": "node20"}})
    assert any("composite action" in error for error in errors)


def _update_gate_step(changes):
    return lambda jobs, job, needle: _step_with(jobs, job, needle).update(changes)


def _move_gate_step_ahead(jobs, job, needle):
    steps = jobs[job]["steps"]
    steps.insert(1, steps.pop(steps.index(_step_with(jobs, job, needle))))


def _move_gate_step_to_another_job(jobs, job, needle):
    step = _step_with(jobs, job, needle)
    jobs[job]["steps"].remove(step)
    jobs["elsewhere"] = {"runs-on": "windows-latest", "steps": [step]}


def _comment_out_gate_step(jobs, job, needle):
    step = _step_with(jobs, job, needle)
    step["run"] = "".join(f"# {line}\n" for line in str(step.get("run", "")).splitlines())
    step.pop("uses", None)


@pytest.mark.parametrize(("workflow", "job", "needle"), GATE_STEPS)
@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        pytest.param(_update_gate_step({"if": False}), "missing required", id="if-false"),
        pytest.param(_update_gate_step({"if": "${{ false }}"}), "missing required", id="if-false-expression"),
        pytest.param(_update_gate_step({"continue-on-error": True}), "missing required", id="non-blocking"),
        pytest.param(
            _update_gate_step({"if": "github.event_name == 'x'"}), "must be unconditional", id="conditional"
        ),
        pytest.param(_move_gate_step_ahead, "must run after the gate before it", id="moved-ahead"),
        pytest.param(_move_gate_step_to_another_job, "missing required", id="moved-to-another-job"),
        pytest.param(_comment_out_gate_step, "missing required", id="commented-out"),
    ],
)
def test_a_broken_gate_step_fails_the_check(workflow, job, needle, mutate, message):
    assert message in _gate_errors(workflow, lambda jobs: mutate(jobs, job, needle))


def _insert_candidate_code(code):
    return lambda jobs: jobs["verify-candidate"]["steps"].insert(5, {"run": code})


def _stage_after_the_candidate(jobs):
    steps = jobs["verify-candidate"]["steps"]
    stage = next(step for step in steps if step.get("name") == "Stage the release assets")
    steps.remove(stage)
    steps.append(stage)


def _publish_checks_out_another_ref(jobs):
    checkout = next(
        step for step in jobs["publish-release"]["steps"] if "checkout" in str(step.get("uses"))
    )
    checkout["with"]["ref"] = "${{ inputs.release_tag }}"


def _publish_before_authorization(jobs):
    steps = jobs["publish-release"]["steps"]
    steps.insert(0, steps.pop(1))


def _keep_credentials(job):
    return lambda jobs: _step_with(jobs, job, "actions/checkout@")["with"].update(
        {"persist-credentials": True}
    )


def _append_step(job, step):
    return lambda jobs: jobs[job]["steps"].append(step)


def _disable_package_step(needle):
    return lambda jobs: _step_with(jobs, "package", needle).update({"if": False})


@pytest.mark.parametrize(
    ("workflow", "mutate", "message"),
    [
        pytest.param(
            "release-promote.yml",
            lambda jobs: jobs["publish-release"].pop("environment"),
            "publish-release must use environment: release",
            id="publish-environment-missing",
        ),
        pytest.param(
            "release-promote.yml",
            lambda jobs: jobs["publish-release"].update(environment="staging"),
            "publish-release must use environment: release",
            id="publish-environment-staging",
        ),
        pytest.param(
            "release-promote.yml",
            lambda jobs: jobs["verify-candidate"].update(environment="release"),
            "verify-candidate must not use environment: release",
            id="verify-environment-release",
        ),
        pytest.param(
            "release-promote.yml",
            lambda jobs: jobs["publish-release"].update(needs=["verify-candidate", "other"]),
            "publish-release must need exactly verify-candidate",
            id="publish-needs-extra-job",
        ),
        pytest.param(
            "release-promote.yml",
            lambda jobs: jobs["publish-release"]["steps"].append({"run": "Start-Process .\\AudioForge.exe"}),
            "publish-release must not run candidate code",
            id="publish-runs-exe",
        ),
        pytest.param(
            "release-promote.yml",
            lambda jobs: jobs["publish-release"]["steps"].append({"run": "msiexec /i candidate.msi"}),
            "publish-release must not run candidate code",
            id="publish-runs-msiexec",
        ),
        pytest.param(
            "release-promote.yml",
            lambda jobs: jobs["publish-release"]["steps"].append(
                {"run": "python -m pip install candidate"}
            ),
            "publish-release must not run candidate code",
            id="publish-installs-with-pip",
        ),
        pytest.param(
            "release-promote.yml",
            lambda jobs: jobs["publish-release"]["steps"].append(
                {"uses": "actions/setup-python@" + "a" * 40}
            ),
            "publish-release must not run candidate code",
            id="publish-sets-up-python",
        ),
        pytest.param(
            "release-promote.yml",
            lambda jobs: jobs["verify-candidate"]["steps"].append(
                {"run": "gh release create $env:RELEASE_TAG"}
            ),
            "only publish-release may run 'gh release create'",
            id="verify-creates-release",
        ),
        pytest.param(
            "release-promote.yml",
            lambda jobs: jobs["verify-candidate"]["steps"].append(
                {"run": "gh release upload $env:RELEASE_TAG asset.7z"}
            ),
            "only publish-release may run 'gh release upload'",
            id="verify-uploads-asset",
        ),
        *(
            pytest.param(
                workflow, mutate, f"{job} must use environment: release", id=f"{job}-environment-{case}"
            )
            for workflow, job in (
                ("release-hardware-qualify.yml", "qualify-hardware"),
                ("release-hardware-matrix.yml", "assemble"),
            )
            for case, mutate in (
                ("missing", lambda jobs, job=job: jobs[job].pop("environment")),
                ("staging", lambda jobs, job=job: jobs[job].update(environment="staging")),
            )
        ),
        *(
            pytest.param(
                "release-promote.yml", _insert_candidate_code(code),
                "runs candidate code before the release files are staged", id=f"{case}-before-staging",
            )
            for case, code in (
                ("msi-smoke", "python python/tools/msi_smoke.py --msi x --install-uninstall"),
                ("start-process", 'Start-Process -FilePath "$extract\\AudioForge.exe"'),
                ("package-smoke", "python python/tools/package_smoke.py --dist x"),
            )
        ),
        pytest.param(
            "release-promote.yml", _stage_after_the_candidate,
            "must run after the gate before it", id="staging-behind-the-candidate",
        ),
        pytest.param(
            "release-promote.yml", _publish_checks_out_another_ref,
            "missing required", id="publish-checks-out-another-ref",
        ),
        pytest.param(
            "release-promote.yml", _publish_before_authorization,
            "must authorize the dispatch", id="publish-step-before-authorization",
        ),
        pytest.param(
            "release-promote.yml",
            lambda jobs: jobs["publish-release"].update({"continue-on-error": True}),
            "publish-release: the dispatch authorization must be unconditional",
            id="publish-job-non-blocking",
        ),
        *(
            pytest.param(
                "release-promote.yml", _keep_credentials(job),
                f"{job}: missing required promotion gate 'persist-credentials: false'",
                id=f"{job}-keeps-credentials",
            )
            for job in ("verify-candidate", "publish-release")
        ),
        pytest.param(
            "cache-cleanup.yml",
            _append_step("cleanup", {"uses": "actions/checkout@" + "a" * 40}),
            "must not use actions or check out code", id="cache-cleanup-checks-out-code",
        ),
        pytest.param(
            "weekly-checks.yml",
            lambda jobs: jobs["source"]["steps"].insert(
                0, {"uses": "actions/cache@" + "a" * 40, "with": {"path": "x", "key": "y"}}
            ),
            "source must hydrate without the Actions cache", id="weekly-source-cached",
        ),
        pytest.param(
            "weekly-checks.yml",
            _append_step("audit", {"uses": "actions/upload-artifact@" + "a" * 40}),
            "must not publish or upload anything", id="weekly-audit-uploads",
        ),
        pytest.param(
            "weekly-checks.yml",
            _append_step(
                "audit",
                {"uses": "actions/cache@" + "a" * 40, "with": {"path": "~/.cargo/advisory-db", "key": "k"}},
            ),
            "audit must read the current advisory database", id="weekly-audit-caches-advisories",
        ),
        *(
            pytest.param(
                "package-check.yml", _disable_package_step(needle),
                "missing required package check gate", id=f"package-check-step-disabled-{needle}",
            )
            for needle in (
                "fetch_release_assets.py --force",
                "maturin develop --release --locked",
                "python/tools/verify_release_assets.py",
                "build_exe.ps1",
                "python/tools/package_smoke.py",
                "--smoke-test",
                "build_msi.ps1",
                "python/tools/msi_smoke.py",
            )
        ),
        *(
            pytest.param(
                "package-check.yml", _append_step("package", step),
                "must not publish or upload anything", id=f"package-check-{case}",
            )
            for case, step in (
                ("uploads-an-artifact", {"uses": "actions/upload-artifact@" + "a" * 40, "with": {"path": "dist"}}),
                ("creates-a-release", {"run": "gh release create v1.0.0"}),
                ("pushes", {"run": "git push origin HEAD"}),
            )
        ),
    ],
)
def test_gate_check_rejects_the_workflow_mutation(workflow, mutate, message):
    assert message in _gate_errors(workflow, mutate)


def test_weekly_checks_pass_the_gate_check_as_committed():
    assert _gate_errors("weekly-checks.yml", lambda jobs: None) == ""


@pytest.mark.parametrize(
    ("job", "permissions"),
    [
        ("verify-candidate", {"actions": "read", "contents": "write"}),
        ("verify-candidate", {"contents": "read"}),
        ("verify-candidate", "write-all"),
        ("publish-release", {"actions": "read", "contents": "write"}),
        ("publish-release", {"contents": "write", "id-token": "write"}),
        ("publish-release", {"contents": "read"}),
    ],
)
def test_promotion_job_permissions_are_exact(job, permissions):
    workflow = _workflow("release-promote.yml")
    workflow["jobs"][job]["permissions"] = permissions
    errors: list[str] = []

    check_workflows._check_permissions("release-promote.yml", workflow, errors)

    assert errors == [
        f"release-promote.yml: {job} must have only "
        + " and ".join(
            f"{scope}: {access}"
            for scope, access in check_workflows.PROMOTE_JOB_PERMISSIONS[job].items()
        )
    ]


def test_only_the_publish_job_of_promotion_can_write():
    workflow = _workflow("release-promote.yml")
    writers = [
        name for name, job in workflow["jobs"].items() if "write" in job["permissions"].values()
    ]
    assert writers == ["publish-release"]
    assert workflow["permissions"] == {"contents": "read"}
    assert all(
        step["with"]["persist-credentials"] is False
        for job in workflow["jobs"].values()
        for step in job["steps"]
        if str(step.get("uses", "")).startswith("actions/checkout@")
    )


def test_ci_rust_tests_scan_for_the_skip_lines_the_tests_print():
    """The scan pattern matches every skip notice in rust-core's tests and no test name."""
    import re

    workflow = _workflow("ci.yml")
    run = _step_named(workflow["jobs"]["rust-tests"], "Rust tests")["run"]
    scan = re.search(r"-Pattern '([^']+)'", run)
    assert scan is not None
    pattern = re.compile(scan.group(1), re.IGNORECASE)
    for notice in (
        "SKIPPED repository_df_dll_loads_when_present: df.dll absent",
        "Skipping native DeepFilter silence regression: no library",
        "skipping deepfilter recovery mix: backend unavailable",
        "Skipping model-optional Silero VAD coverage: missing",
        "test dsp::x::y ... Skipping model-optional pinned Silero hash coverage",
    ):
        assert pattern.search(notice), notice
    for line in (
        "test audio::processor::tests::gate_skipped_when_bypassed ... ok",
        "test result: ok. 581 passed; 0 failed; 10 ignored; 0 measured; 0 filtered out",
    ):
        assert not pattern.search(line), line


def test_ci_and_release_scan_the_rust_test_output_for_the_same_skip_notices():
    scans = set()
    for workflow in ("ci.yml", "release-package.yml"):
        document = _workflow(workflow)
        run = _step_named(document["jobs"]["rust-tests"], "Rust tests")["run"]
        scans.add(next(line for line in run.splitlines() if "-Pattern" in line))
    assert len(scans) == 1


def test_package_check_runs_on_master_pushes_and_on_pull_requests_touching_packaging():
    workflow = _workflow("package-check.yml")
    triggers = workflow.get("on", workflow.get(True))
    assert set(triggers) == {"push", "pull_request"}
    assert triggers["push"] == {"branches": ["master"]}
    paths = triggers["pull_request"]["paths"]
    for packaged in (
        "AudioForge.spec",
        "build_exe.ps1",
        "build_msi.ps1",
        "release-assets.json",
        "requirements/**",
        "rust-core/**",
        "python/mic_eq/**",
    ):
        assert packaged in paths
    assert workflow["permissions"] == {"contents": "read"}
    errors: list[str] = []
    check_workflows._check_permissions("package-check.yml", workflow, errors)
    assert errors == []


def test_package_check_accepts_the_wix_eula_in_every_msi_build():
    runs = "\n".join(str(step.get("run", "")) for step in _workflow("package-check.yml")["jobs"]["package"]["steps"])
    assert runs.count("build_msi.ps1") == runs.count("-AcceptWixEula") == 2


def test_package_check_builds_with_the_project_interpreter_and_the_pinned_ort():
    source = _workflow_text("package-check.yml")
    errors: list[str] = []

    check_workflows._check_python_runtime("package-check.yml", source, errors)
    assert errors == []

    check_workflows._check_python_runtime(
        "package-check.yml", source.replace("ORT_PREFER_DYNAMIC_LINK=1", ""), errors
    )
    assert any("dynamic CPU ORT linking" in error for error in errors)


def test_semgrep_rulesets_clone_pinned_collections_and_keep_registry_packs(tmp_path, monkeypatch):
    commit = "a" * 40
    rulesets = tmp_path / "semgrep-rulesets.txt"
    rulesets.write_text(
        f"# comment\np/python\n\n"
        f"git https://github.com/acme/rules-repo {commit} python rs/x.yml\n"
        "p/rust\n",
        encoding="utf-8",
    )
    cloned = []
    monkeypatch.setattr(run_semgrep, "RULESET_FILE", rulesets)
    monkeypatch.setattr(run_semgrep, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(run_semgrep, "RULES_DIR", tmp_path / "build" / "semgrep-rules")
    monkeypatch.setattr(run_semgrep, "_checkout_rules", lambda *args: cloned.append(args))

    assert run_semgrep._rulesets() == [
        "p/python",
        "build/semgrep-rules/acme-rules-repo/python",
        "build/semgrep-rules/acme-rules-repo/rs/x.yml",
        "p/rust",
    ]
    assert cloned == [
        (
            "https://github.com/acme/rules-repo",
            commit,
            tmp_path / "build" / "semgrep-rules" / "acme-rules-repo",
        )
    ]


@pytest.mark.parametrize(
    "line",
    [
        "git https://github.com/acme/rules " + "a" * 40,
        "git https://github.com/acme/rules " + "a" * 39 + " python",
        "git https://github.com/acme/rules main python",
        "git https://example.com/acme/rules " + "a" * 40 + " python",
        "git git@github.com:acme/rules.git " + "a" * 40 + " python",
        "git https://github.com/acme/rules " + "a" * 40 + " ../outside",
        "git https://github.com/acme/rules " + "a" * 40 + " python/../../outside",
        "git https://github.com/acme/rules " + "a" * 40 + " /absolute",
        "git https://github.com/acme/rules " + "A" * 40 + " python",
    ],
)
def test_semgrep_rulesets_reject_unpinned_or_escaping_collection_lines(tmp_path, monkeypatch, line):
    rulesets = tmp_path / "semgrep-rulesets.txt"
    rulesets.write_text(line + "\n", encoding="utf-8")
    monkeypatch.setattr(run_semgrep, "RULESET_FILE", rulesets)
    monkeypatch.setattr(
        run_semgrep, "_checkout_rules", lambda *args: pytest.fail("nothing may be fetched")
    )

    with pytest.raises(RuntimeError, match="Unusable semgrep collection line"):
        run_semgrep._rulesets()


def test_repository_semgrep_collections_are_pinned_to_full_commits():
    lines = [
        line.strip()
        for line in run_semgrep.RULESET_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip().startswith("git ")
    ]
    matches = [run_semgrep.COLLECTION_LINE.fullmatch(line) for line in lines]
    owners = sorted(match[2] for match in matches if match is not None)

    assert None not in matches
    assert owners == ["apiiro", "elttam", "trailofbits"]
    assert not [
        line for line in run_semgrep.RULESET_FILE.read_text(encoding="utf-8").splitlines()
        if line.startswith("https://")
    ]


def test_semgrep_collection_checkout_pins_the_requested_commit(tmp_path):
    git = shutil.which("git")
    if git is None:
        pytest.skip("git is required")
    source = tmp_path / "source"
    source.mkdir()

    def run_git(*args, cwd=source):
        return subprocess.run(
            [git, "-c", "core.longpaths=true", "-c", "user.name=t", "-c", "user.email=t@example.test", *args],
            cwd=cwd, check=True, capture_output=True, text=True,
        ).stdout.strip()

    run_git("init", "--quiet")
    run_git("config", "uploadpack.allowAnySHA1InWant", "true")
    (source / "rule.yml").write_text("first\n", encoding="utf-8")
    run_git("add", ".")
    run_git("commit", "--quiet", "-m", "first")
    first = run_git("rev-parse", "HEAD")
    (source / "rule.yml").write_text("second\n", encoding="utf-8")
    run_git("commit", "--quiet", "-am", "second")
    second = run_git("rev-parse", "HEAD")
    checkout = tmp_path / "build" / "semgrep-rules" / "acme-rules"

    run_semgrep._checkout_rules(source.as_uri(), first, checkout)
    assert run_git("rev-parse", "HEAD", cwd=checkout) == first
    assert (checkout / "rule.yml").read_text(encoding="utf-8") == "first\n"

    run_semgrep._checkout_rules(source.as_uri(), second, checkout)
    assert run_git("rev-parse", "HEAD", cwd=checkout) == second
    assert (checkout / "rule.yml").read_text(encoding="utf-8") == "second\n"

    # An existing checkout of the pinned commit needs no network.
    run_semgrep._checkout_rules("https://invalid.invalid/none.git", second, checkout)

    with pytest.raises(RuntimeError, match="git fetch failed"):
        run_semgrep._checkout_rules(source.as_uri(), "0" * 40, checkout)


def test_semgrep_run_fails_before_scanning_when_a_collection_cannot_be_fetched(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(run_semgrep, "REPO_ROOT", tmp_path)

    def unreachable(path):
        raise RuntimeError("git fetch failed for https://github.com/acme/rules")

    monkeypatch.setattr(run_semgrep, "_scan_command", unreachable)
    monkeypatch.setattr(sys, "argv", ["run_semgrep.py", "--sarif", str(tmp_path / "out.sarif")])
    monkeypatch.setattr(
        run_semgrep.subprocess, "run", lambda *args, **kwargs: pytest.fail("semgrep must not run")
    )

    assert run_semgrep.main() == 2
    assert "git fetch failed" in capsys.readouterr().err


@pytest.mark.parametrize("workflow", sorted(check_workflows.DISPATCH_WORKFLOWS))
@pytest.mark.parametrize(
    "triggers",
    [
        {"workflow_dispatch": None, "workflow_call": None},
        {"workflow_dispatch": None, "push": {"branches": ["master"]}},
        {"workflow_dispatch": None, "schedule": [{"cron": "0 3 * * *"}]},
        {"workflow_dispatch": None, "pull_request": None},
        {"workflow_call": None},
        ["workflow_dispatch", "release"],
        "push",
    ],
)
def test_dispatch_workflows_accept_no_trigger_but_workflow_dispatch(workflow, triggers):
    document = _workflow(workflow)
    errors: list[str] = []
    check_workflows._check_triggers_and_expressions(workflow, document, errors)
    assert errors == []

    key = next(key for key in document if key in ("on", True))
    document[key] = triggers
    check_workflows._check_triggers_and_expressions(workflow, document, errors)

    assert any("only workflow_dispatch may trigger this workflow" in error for error in errors)


def test_other_workflows_may_keep_their_own_triggers():
    document = _workflow("ci.yml")
    errors: list[str] = []
    check_workflows._check_triggers_and_expressions("ci.yml", document, errors)
    assert errors == []


# The cache cleanup uses no actions at all; _check_cache_cleanup enforces that.
@pytest.mark.parametrize(
    "workflow",
    sorted(
        path.name
        for path in check_workflows.WORKFLOW_DIR.glob("*.yml")
        if path.name != check_workflows.CACHE_CLEANUP_WORKFLOW
    ),
)
def test_no_checkout_keeps_its_token(workflow):
    document = _workflow(workflow)
    checkouts = [
        step
        for job in document["jobs"].values()
        for step in job["steps"]
        if str(step.get("uses", "")).startswith("actions/checkout@")
    ]
    assert checkouts
    assert all(step["with"]["persist-credentials"] is False for step in checkouts)

    for broken in ({}, {"persist-credentials": True}, {"persist-credentials": "false"}):
        checkouts[0]["with"] = dict(broken)
        errors: list[str] = []
        check_workflows._check_checkout_credentials(workflow, document, errors)
        assert len(errors) == 1 and "persist-credentials: false" in errors[0]


@pytest.mark.parametrize(
    ("workflow", "job"),
    [
        ("release-promote.yml", "publish-release"),
        ("release-hardware-qualify.yml", "qualify-hardware"),
        ("release-hardware-matrix.yml", "assemble"),
    ],
)
def test_the_privileged_job_of_each_dispatch_workflow_is_bound_to_the_release_environment(
    workflow, job
):
    assert _workflow(workflow)["jobs"][job]["environment"] == "release"


def test_promotion_stages_and_uploads_the_release_files_before_the_candidate_runs():
    steps = _workflow("release-promote.yml")["jobs"]["verify-candidate"]["steps"]
    names = [step.get("name", step.get("uses", "")) for step in steps]
    stage = names.index("Stage the release assets")
    upload = next(i for i, step in enumerate(steps) if str(step.get("uses", "")).startswith("actions/upload-artifact@"))
    verify = names.index("Verify exact candidate and automated qualification binding")
    assert stage < upload < verify
    assert steps[upload]["with"]["retention-days"] == 7
    for step in steps[:upload]:
        run = str(step.get("run", ""))
        assert not any(marker in run for marker in check_workflows.PROMOTE_CANDIDATE_RUNNERS)
    assert "msi_smoke.py" in steps[verify]["run"] and "--smoke-test" in steps[verify]["run"]


@pytest.mark.parametrize("workflow", ["ci.yml", "release-package.yml"])
@pytest.mark.parametrize(
    ("edit", "expected"),
    [
        (lambda run: run.replace("{ throw \"Rust tests skipped", "{ Write-Host \"Rust tests skipped"), "skipped"),
        (lambda run: run.replace("{ throw \"Rust tests failed", "{ Write-Host \"Rust tests failed"), "LASTEXITCODE"),
        (lambda run: run.replace("$skipped = ", "$notices = "), "skipped"),
        (lambda run: run.replace("Select-String", "Get-Content"), "Select-String"),
    ],
)
def test_the_rust_skip_scan_must_fail_the_step(workflow, edit, expected):
    def mutate(jobs):
        step = _step_named(jobs["rust-tests"], "Rust tests")
        edited = edit(step["run"])
        assert edited != step["run"]
        step["run"] = edited

    errors = _ci_errors(mutate) if workflow == "ci.yml" else _release_job_errors(mutate)

    assert "missing required DeepFilter gate" in errors and expected in errors


def test_package_check_watches_every_input_of_the_bundle_build():
    workflow = _workflow("package-check.yml")
    paths = workflow.get("on", workflow.get(True))["pull_request"]["paths"]
    for packaged in (
        "rust-toolchain.toml",
        ".cargo/**",
        "AudioForge.ico",
        "LICENSE",
        "AudioForge.spec",
        "pyinstaller-hooks/**",
        "installer/**",
        "licenses/**",
    ):
        assert packaged in paths


def _source_repository(tmp_path):
    git = shutil.which("git")
    if git is None:
        pytest.skip("git is required")
    source = tmp_path / "source"
    source.mkdir()

    def run_git(*args, cwd=source):
        result = subprocess.run(
            [git, "-c", "core.longpaths=true", "-c", "user.name=t", "-c", "user.email=t@example.test", *args],
            cwd=cwd, check=False, capture_output=True, text=True,
        )
        assert result.returncode == 0, result.stderr
        return result.stdout.strip()

    run_git("init", "--quiet")
    run_git("config", "uploadpack.allowAnySHA1InWant", "true")
    (source / "rule.yml").write_text("pinned\n", encoding="utf-8")
    run_git("add", ".")
    run_git("commit", "--quiet", "-m", "pinned")
    return source, run_git("rev-parse", "HEAD"), run_git


def test_semgrep_collection_checkout_discards_edited_and_added_files(tmp_path):
    source, commit, run_git = _source_repository(tmp_path)
    checkout = tmp_path / "build" / "semgrep-rules" / "acme-rules"
    run_semgrep._checkout_rules(source.as_uri(), commit, checkout)

    (checkout / "rule.yml").write_text("edited\n", encoding="utf-8")
    (checkout / "extra.yml").write_text("rules: []\n", encoding="utf-8")
    (checkout / "nested").mkdir()
    (checkout / "nested" / "more.yml").write_text("rules: []\n", encoding="utf-8")
    # No network is needed for a checkout that is already at the pinned commit.
    run_semgrep._checkout_rules("https://invalid.invalid/none.git", commit, checkout)

    assert (checkout / "rule.yml").read_text(encoding="utf-8") == "pinned\n"
    assert not (checkout / "extra.yml").exists() and not (checkout / "nested").exists()
    assert run_git("status", "--porcelain", "--ignored", cwd=checkout) == ""


def test_semgrep_collection_checkout_needs_git(tmp_path, monkeypatch):
    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(run_semgrep.subprocess, "run", no_git)

    with pytest.raises(RuntimeError, match="git is required"):
        run_semgrep._checkout_rules("https://github.com/acme/rules", "a" * 40, tmp_path / "checkout")


def test_semgrep_collection_git_commands_time_out(tmp_path, monkeypatch):
    timeouts = []

    def hang(command, **kwargs):
        timeouts.append(kwargs.get("timeout"))
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(run_semgrep.subprocess, "run", hang)

    with pytest.raises(RuntimeError, match="took over"):
        run_semgrep._checkout_rules("https://github.com/acme/rules", "a" * 40, tmp_path / "checkout")
    assert timeouts == [run_semgrep.GIT_TIMEOUT_SECONDS]


def test_semgrep_run_exits_with_2_and_names_the_problem_when_git_is_missing(
    tmp_path, monkeypatch, capsys
):
    rulesets = tmp_path / "semgrep-rulesets.txt"
    rulesets.write_text(
        f"git https://github.com/acme/rules {'a' * 40} python\n", encoding="utf-8"
    )
    monkeypatch.setattr(run_semgrep, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(run_semgrep, "RULESET_FILE", rulesets)
    monkeypatch.setattr(run_semgrep, "RULES_DIR", tmp_path / "build" / "semgrep-rules")
    monkeypatch.setattr(sys, "argv", ["run_semgrep.py", "--sarif", str(tmp_path / "out.sarif")])

    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(run_semgrep.subprocess, "run", no_git)

    assert run_semgrep.main() == 2
    assert "git is required" in capsys.readouterr().err


def test_actions_write_belongs_to_the_cache_cleanup_job_alone():
    cleanup = _workflow("cache-cleanup.yml")
    errors: list[str] = []
    check_workflows._check_permissions("cache-cleanup.yml", cleanup, errors)
    assert errors == []

    cleanup["jobs"]["cleanup"]["permissions"]["contents"] = "write"
    check_workflows._check_permissions("cache-cleanup.yml", cleanup, errors)
    assert errors == ["cache-cleanup.yml: cleanup must have only actions: write"]

    weekly = _workflow("weekly-checks.yml")
    weekly["jobs"]["audit"]["permissions"] = {"actions": "write"}
    errors = []
    check_workflows._check_permissions("weekly-checks.yml", weekly, errors)
    assert errors == ["weekly-checks.yml: job audit must not request write permission"]


@pytest.mark.parametrize(
    ("value", "accepted"),
    [
        ("${{ steps.meta.outputs.release_tag }}", True),
        ("${{ needs.package-windows.outputs.source_revision }}", True),
        ("${{ inputs.release_tag }}", False),
        ("${{ steps.meta.outputs.release_tag || inputs.release_tag }}", False),
        ("${{ steps.a.outputs.b }}${{ steps.c.outputs.d }}", False),
        ("v1.0.0", False),
    ],
)
def test_release_af_variables_must_be_exactly_one_step_or_job_output(value, accepted):
    def mutate(jobs):
        step = _step_named(jobs["package-windows"], "Create release archive")
        step["env"]["AF_ARCHIVE"] = value

    errors = _release_job_errors(mutate)

    assert ("AF_ARCHIVE must be exactly one step or job output" not in errors) is accepted
