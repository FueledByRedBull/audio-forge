"""Lightweight packaging sanity checks for the portable Windows bundle."""

from __future__ import annotations

import argparse
import ast
import json
import sys
import sysconfig
import tomllib
from pathlib import Path

from prune_bundle import (
    UNUSED_QT_PLUGIN_PATHS,
    is_app_local_system_ucrt,
    is_unused_ffmpeg_payload,
)
from verify_release_assets import load_asset_manifest


REPO_ROOT = Path(__file__).resolve().parents[2]
REQUIRED_BUNDLE_FILES = (
    "AudioForge.exe",
    "_internal/PySide6/QtMultimedia.pyd",
    "_internal/PySide6/Qt6Multimedia.dll",
    # Listening comparison sends raw PCM through QAudioSink on Windows.
    "_internal/PySide6/plugins/multimedia/windowsmediaplugin.dll",
    # The main window, the setup dialogs, Auto-EQ, Voice Setup and the listening comparison are Qt Quick scenes
    # using the Basic controls style; the shared types beside them need their qmldir.
    "_internal/mic_eq/ui/qml/ActionMenuPopup.qml",
    "_internal/mic_eq/ui/qml/AutoEqCalibration.qml",
    "_internal/mic_eq/ui/qml/BodyText.qml",
    "_internal/mic_eq/ui/qml/Btn.qml",
    "_internal/mic_eq/ui/qml/Caption.qml",
    "_internal/mic_eq/ui/qml/ChainSwitch.qml",
    "_internal/mic_eq/ui/qml/CheckMark.qml",
    "_internal/mic_eq/ui/qml/Chevron.qml",
    "_internal/mic_eq/ui/qml/Chip.qml",
    "_internal/mic_eq/ui/qml/ChoiceBox.qml",
    "_internal/mic_eq/ui/qml/CloseCross.qml",
    "_internal/mic_eq/ui/qml/CommandPalette.qml",
    "_internal/mic_eq/ui/qml/CompactWindow.qml",
    "_internal/mic_eq/ui/qml/ControlRow.qml",
    "_internal/mic_eq/ui/qml/DialogHeader.qml",
    "_internal/mic_eq/ui/qml/Disclosure.qml",
    "_internal/mic_eq/ui/qml/EqualizerPage.qml",
    "_internal/mic_eq/ui/qml/EscChip.qml",
    "_internal/mic_eq/ui/qml/FadeIn.qml",
    "_internal/mic_eq/ui/qml/Fader.qml",
    "_internal/mic_eq/ui/qml/FilePickerWindow.qml",
    "_internal/mic_eq/ui/qml/FirstRunSetup.qml",
    "_internal/mic_eq/ui/qml/FocusRing.qml",
    "_internal/mic_eq/ui/qml/GlassPanel.qml",
    "_internal/mic_eq/ui/qml/HealthChip.qml",
    "_internal/mic_eq/ui/qml/HealthPage.qml",
    "_internal/mic_eq/ui/qml/HealthRow.qml",
    "_internal/mic_eq/ui/qml/Hint.qml",
    "_internal/mic_eq/ui/qml/HoldBtn.qml",
    "_internal/mic_eq/ui/qml/IconBtn.qml",
    "_internal/mic_eq/ui/qml/Inspector.qml",
    "_internal/mic_eq/ui/qml/InspectorPanel.qml",
    "_internal/mic_eq/ui/qml/KeyButton.qml",
    "_internal/mic_eq/ui/qml/LatencyCalibration.qml",
    "_internal/mic_eq/ui/qml/LevelReadout.qml",
    "_internal/mic_eq/ui/qml/LineIcon.qml",
    "_internal/mic_eq/ui/qml/LinkBtn.qml",
    "_internal/mic_eq/ui/qml/ListeningComparison.qml",
    "_internal/mic_eq/ui/qml/Look.qml",
    "_internal/mic_eq/ui/qml/Main.qml",
    "_internal/mic_eq/ui/qml/MessageWindow.qml",
    "_internal/mic_eq/ui/qml/ModelButton.qml",
    "_internal/mic_eq/ui/qml/MuteBanner.qml",
    "_internal/mic_eq/ui/qml/MuteBtn.qml",
    "_internal/mic_eq/ui/qml/MuteButton.qml",
    "_internal/mic_eq/ui/qml/MutedText.qml",
    "_internal/mic_eq/ui/qml/NavRow.qml",
    "_internal/mic_eq/ui/qml/NumberBox.qml",
    "_internal/mic_eq/ui/qml/OverviewPage.qml",
    "_internal/mic_eq/ui/qml/Page.qml",
    "_internal/mic_eq/ui/qml/Panel.qml",
    "_internal/mic_eq/ui/qml/Picker.qml",
    "_internal/mic_eq/ui/qml/ProgressTrack.qml",
    "_internal/mic_eq/ui/qml/PushButton.qml",
    "_internal/mic_eq/ui/qml/qmldir",
    "_internal/mic_eq/ui/qml/RecordingProgress.qml",
    "_internal/mic_eq/ui/qml/Scene.qml",
    "_internal/mic_eq/ui/qml/ScrollArea.qml",
    "_internal/mic_eq/ui/qml/ScrollPage.qml",
    "_internal/mic_eq/ui/qml/SectionLabel.qml",
    "_internal/mic_eq/ui/qml/SettingRow.qml",
    "_internal/mic_eq/ui/qml/SettingsPage.qml",
    "_internal/mic_eq/ui/qml/Sidebar.qml",
    "_internal/mic_eq/ui/qml/StateMark.qml",
    "_internal/mic_eq/ui/qml/StatusChip.qml",
    "_internal/mic_eq/ui/qml/StatusMark.qml",
    "_internal/mic_eq/ui/qml/StatusText.qml",
    "_internal/mic_eq/ui/qml/StepMark.qml",
    "_internal/mic_eq/ui/qml/Surface.qml",
    "_internal/mic_eq/ui/qml/SwitchButton.qml",
    "_internal/mic_eq/ui/qml/TextPromptWindow.qml",
    "_internal/mic_eq/ui/qml/Tip.qml",
    "_internal/mic_eq/ui/qml/Title.qml",
    "_internal/mic_eq/ui/qml/Toggle.qml",
    "_internal/mic_eq/ui/qml/Toolbar.qml",
    "_internal/mic_eq/ui/qml/ValueBox.qml",
    "_internal/mic_eq/ui/qml/VoiceSetup.qml",
    "_internal/PySide6/Qt6Quick.dll",
    # Qt6Quick.dll links Qt6OpenGL.dll at load time, and libshiboken imports the
    # QtOpenGL binding when the Qt Quick bindings load: the frozen app fails without both.
    "_internal/PySide6/Qt6OpenGL.dll",
    "_internal/PySide6/QtOpenGL.pyd",
    # Qt loads AudioForge.ico through it; a missing plugin silently drops the icon.
    "_internal/PySide6/plugins/imageformats/qico.dll",
    "_internal/PySide6/qml/QtQuick/Controls/Basic/qmldir",
    "_internal/df.dll",
    "_internal/onnxruntime.dll",
    "_internal/onnxruntime_providers_shared.dll",
    "_internal/models/DeepFilterNet3_ll_onnx.tar.gz",
    "_internal/models/DeepFilterNet3_onnx.tar.gz",
    "_internal/models/silero_vad.onnx",
    "_internal/audioforge-build.json",
    "_internal/licenses/LICENSE",
    "_internal/licenses/GPL-3.0.txt",
    "_internal/licenses/dependencies/inventory.json",
    "_internal/licenses/DeepFilterNet-LICENSE.txt",
    "_internal/licenses/ONNXRuntime-LICENSE.txt",
    "_internal/licenses/ONNXRuntime-ThirdPartyNotices.txt",
    "_internal/licenses/Silero-VAD-LICENSE.txt",
    "_internal/licenses/THIRD_PARTY_NOTICES.md",
    "_internal/licenses/QtForPython-6.11.1-NOTICES.txt",
)
# SciPy is a development-only dependency: nothing under python/mic_eq may import
# it, and neither SciPy package directory may appear in the bundle.
SCIPY_BUNDLE_DIRS = ("_internal/scipy", "_internal/scipy.libs")
REQUIRED_MANIFEST_ASSETS = (
    "df.dll",
    "target/onnxruntime-cpu/lib/onnxruntime.dll",
    "target/onnxruntime-cpu/lib/onnxruntime.lib",
    "target/onnxruntime-cpu/lib/onnxruntime_providers_shared.dll",
    "models/DeepFilterNet3_ll_onnx.tar.gz",
    "models/DeepFilterNet3_onnx.tar.gz",
    "models/silero_vad.onnx",
)


def _contains(path: str, needle: str) -> bool:
    return needle in (REPO_ROOT / path).read_text(encoding="utf-8")


def _load_asset_manifest() -> tuple[list[dict[str, object]], list[str]]:
    manifest_path = REPO_ROOT / "release-assets.json"
    if not manifest_path.is_file():
        return [], ["release-assets.json is missing"]
    try:
        manifest = load_asset_manifest(manifest_path, require_metadata=True, platform="windows")
    except ValueError as exc:
        return [], [f"release-assets.json is invalid: {exc}"]

    seen_paths = set(manifest.entries)
    for asset in manifest.assets:
        bundle_path = asset.get("bundle_path")
        if isinstance(bundle_path, str) and bundle_path:
            seen_paths.add(bundle_path.replace("\\", "/"))
    errors = [
        f"release-assets.json is missing required asset {required}"
        for required in REQUIRED_MANIFEST_ASSETS
        if required not in seen_paths
    ]
    return list(manifest.assets), errors


def _spec_list(spec_text: str, keyword: str) -> list[str]:
    for node in ast.walk(ast.parse(spec_text)):
        if isinstance(node, ast.keyword) and node.arg == keyword:
            return ast.literal_eval(node.value)
    return []


def _spec_module_errors(spec_text: str) -> list[str]:
    excludes = _spec_list(spec_text, "excludes")
    errors = [] if "scipy" in excludes else ["AudioForge.spec must exclude scipy"]
    if "PySide6.QtOpenGL" in excludes or "PySide6.QtOpenGL" not in _spec_list(
        spec_text, "hiddenimports"
    ):
        errors.append(
            "AudioForge.spec must list PySide6.QtOpenGL in hiddenimports and not "
            "exclude it: libshiboken needs it to load the Qt Quick bindings"
        )
    return errors


def _scipy_imports(repo_root: Path) -> list[str]:
    found: list[str] = []
    for source in sorted((repo_root / "python" / "mic_eq").rglob("*.py")):
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module, *(f"{node.module}.{a.name}" for a in node.names)]
            else:
                continue
            bad = next((n for n in names if n == "scipy" or n.startswith("scipy.")), None)
            if bad:
                found.append(
                    f"{source.relative_to(repo_root).as_posix()} imports {bad}, "
                    "which is a development-only dependency"
                )
    return found


def check_source_packaging() -> list[str]:
    errors: list[str] = []

    spec_text = (REPO_ROOT / "AudioForge.spec").read_text(encoding="utf-8")
    errors.extend(_spec_module_errors(spec_text))
    errors.extend(_scipy_imports(REPO_ROOT))

    spec_expectations = [
        ("AudioForge.spec", "onnxruntime.dll"),
        ("AudioForge.spec", "df.dll"),
        ("AudioForge.spec", "models"),
        ("AudioForge.spec", "licenses"),
        ("AudioForge.spec", "AudioForge.ico"),
        ("AudioForge.spec", '"ssl",'),
        ("AudioForge.spec", '"_ssl",'),
        ("AudioForge.spec", '"_hashlib",'),
    ]
    script_expectations = [
        ("build_exe.ps1", "$PSScriptRoot"),
        ("build_exe.ps1", "[string]$PythonPath"),
        ("build_exe.ps1", "VIRTUAL_ENV"),
        ("build_exe.ps1", "EXT_SUFFIX"),
        ("build_exe.ps1", "onnxruntime.dll"),
        ("build_exe.ps1", "ORT_PREFER_DYNAMIC_LINK"),
        ("build_exe.ps1", "DeepFilterNet3_ll_onnx.tar.gz"),
        ("build_exe.ps1", "DeepFilterNet3_onnx.tar.gz"),
        ("build_exe.ps1", "silero_vad.onnx"),
        ("build_exe.ps1", "verify_release_assets.py"),
        ("build_exe.ps1", "license_inventory.py"),
        ("build_exe.ps1", "prune_bundle.py"),
        ("build_exe.ps1", "audioforge-build.json"),
        ("python/tools/prune_bundle.py", "is_app_local_system_ucrt"),
        ("python/tools/prune_bundle.py", "is_unused_openssl_payload"),
        ("python/tools/release_provenance.py", "build_bundle_manifest"),
        ("build_msi.ps1", "[string]$PythonPath"),
        ("python/tools/run_semgrep.py", '"--exclude=.venv*"'),
        ("python/tools/run_semgrep.py", '"--exclude=credentials.*"'),
    ]
    runtime_expectations = [
        (
            "python/mic_eq/ui/app_bootstrap.py",
            "configure_deepfilter_runtime_paths(str(lib_path), str(model_dir_with_model))",
        ),
        (
            "rust-core/src/dsp/deepfilter_ffi.rs",
            'const ALLOW_EXTERNAL_DF_ENV: &str = "AUDIOFORGE_ALLOW_EXTERNAL_DF";',
        ),
        (
            "rust-core/src/dsp/deepfilter_ffi.rs",
            "crate::dsp::util::env_flag(ALLOW_EXTERNAL_DF_ENV)",
        ),
        ("launcher.py", "os.add_dll_directory(str(dll_dir))"),
    ]
    for path, needle in [
        *spec_expectations,
        *script_expectations,
        *runtime_expectations,
    ]:
        if not _contains(path, needle):
            errors.append(f"{path}: missing expected packaging reference {needle!r}")

    bootstrap_source = (REPO_ROOT / "python/mic_eq/ui/app_bootstrap.py").read_text(
        encoding="utf-8"
    )
    for forbidden in (
        'os.environ["DEEPFILTER_LIB_PATH"]',
        'os.environ["DEEPFILTER_MODEL_PATH"]',
        'os.environ.setdefault("DEEPFILTER_LIB_PATH"',
        'os.environ.setdefault("DEEPFILTER_MODEL_PATH"',
    ):
        if forbidden in bootstrap_source:
            errors.append(
                "python/mic_eq/ui/app_bootstrap.py must register bundled DeepFilter "
                f"paths directly instead of writing {forbidden!r}"
            )

    _assets, manifest_errors = _load_asset_manifest()
    errors.extend(manifest_errors)

    for notice in REQUIRED_BUNDLE_FILES:
        if not notice.startswith("_internal/licenses/"):
            continue
        source_name = notice.removeprefix("_internal/licenses/")
        if source_name.startswith("dependencies/"):
            continue  # Generated from the locked build environment.
        source_path = (
            REPO_ROOT / "LICENSE"
            if source_name == "LICENSE"
            else REPO_ROOT / "licenses" / source_name
        )
        if not source_path.is_file():
            errors.append(f"required bundle notice source is missing: {source_path}")

    return errors


def _has_bundle_file(dist: Path, relative_path: str) -> bool:
    return (dist / Path(relative_path)).is_file()


def _expected_extension_suffix() -> str:
    return str(sysconfig.get_config_var("EXT_SUFFIX") or ".pyd")


def _packaged_extensions(dist: Path) -> list[Path]:
    extension_dir = dist / "_internal" / "mic_eq"
    return sorted(
        path
        for path in extension_dir.glob("mic_eq_core*.pyd")
        if path.is_file()
    )


def _has_native_extension(dist: Path) -> bool:
    expected = dist / "_internal" / "mic_eq" / (
        "mic_eq_core" + _expected_extension_suffix()
    )
    return expected.is_file()


def _foreign_native_extensions(dist: Path) -> list[Path]:
    expected_name = "mic_eq_core" + _expected_extension_suffix()
    return [path for path in _packaged_extensions(dist) if path.name != expected_name]


def _has_duplicate_native_extension(dist: Path) -> bool:
    duplicate_dir = dist / "_internal" / "mic_eq_core"
    return any(
        path.is_file() and path.name.startswith("mic_eq_core") and path.suffix == ".pyd"
        for path in duplicate_dir.glob("mic_eq_core*.pyd")
    )


def _expected_version() -> str:
    with (REPO_ROOT / "pyproject.toml").open("rb") as handle:
        return str(tomllib.load(handle)["project"]["version"])


def _bundle_version(dist: Path) -> str | None:
    build_info_path = dist / "_internal" / "audioforge-build.json"
    if not build_info_path.is_file():
        return None
    try:
        build_info = json.loads(build_info_path.read_text(encoding="utf-8-sig"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    actual = build_info.get("version")
    return actual if isinstance(actual, str) else None


def _check_bundle_identity(dist: Path) -> list[str]:
    build_info_path = dist / "_internal" / "audioforge-build.json"
    if not build_info_path.is_file():
        return []
    actual = _bundle_version(dist)
    if actual is None:
        return [f"{build_info_path} is invalid or lacks a string version"]
    expected = _expected_version()
    if actual != expected:
        return [
            f"{build_info_path} reports version {actual!r}; expected {expected!r}"
        ]
    return []


def check_dist_bundle(
    dist: Path | None = None,
    *,
    allow_historical_ucrt_for_version: str | None = None,
) -> list[str]:
    if dist is None:
        dist = REPO_ROOT / "dist" / "AudioForge"
    errors: list[str] = []
    if not dist.is_dir():
        errors.append(f"{dist} is missing")
        return errors

    for relative_path in REQUIRED_BUNDLE_FILES:
        if not _has_bundle_file(dist, relative_path):
            errors.append(f"{dist} does not contain {relative_path}")

    if not _has_native_extension(dist):
        errors.append(
            f"{dist} does not contain _internal/mic_eq/mic_eq_core{_expected_extension_suffix()}"
        )

    foreign_extensions = _foreign_native_extensions(dist)
    if foreign_extensions:
        names = ", ".join(path.relative_to(dist).as_posix() for path in foreign_extensions)
        errors.append(f"{dist} contains foreign Python ABI extensions: {names}")

    if _has_duplicate_native_extension(dist):
        errors.append(f"{dist} contains duplicate _internal/mic_eq_core/mic_eq_core*.pyd")

    directml_payloads = sorted(
        path.relative_to(dist).as_posix()
        for path in dist.rglob("*")
        if path.is_file() and path.name.casefold() == "directml.dll"
    )
    if directml_payloads:
        errors.append(
            f"{dist} contains retired DirectML payload(s): " + ", ".join(directml_payloads)
        )
    retired_notice = dist / "_internal" / "licenses" / "DirectML-LICENSE.txt"
    if retired_notice.is_file():
        errors.append(f"{dist} contains the retired DirectML license notice")

    openssl_payloads = sorted(
        path.relative_to(dist).as_posix()
        for path in dist.rglob("*")
        if path.is_file()
        and (
            path.name.casefold() in {"_ssl.pyd", "_hashlib.pyd"}
            or path.name.casefold().startswith("libssl-")
            or path.name.casefold().startswith("libcrypto-")
        )
    )
    if openssl_payloads:
        errors.append(
            f"{dist} contains excluded OpenSSL payload(s): "
            + ", ".join(openssl_payloads)
        )

    ffmpeg_payloads = sorted(
        path.relative_to(dist).as_posix()
        for path in dist.rglob("*")
        if path.is_file() and is_unused_ffmpeg_payload(path)
    )
    if ffmpeg_payloads:
        errors.append(
            f"{dist} contains unused Qt FFmpeg payload(s): "
            + ", ".join(ffmpeg_payloads)
        )

    pythonwin_payloads = sorted(
        path.relative_to(dist).as_posix()
        for path in dist.rglob("*")
        if path.is_file() and path.name.casefold() in {"win32ui.pyd", "mfc140u.dll"}
    )
    if pythonwin_payloads:
        errors.append(
            f"{dist} contains unused Pythonwin/MFC payload(s): "
            + ", ".join(pythonwin_payloads)
        )

    forbidden_ucrt = sorted(
        path.relative_to(dist).as_posix()
        for path in dist.rglob("*")
        if path.is_file() and is_app_local_system_ucrt(path)
    )
    if forbidden_ucrt:
        historical_exception = (
            allow_historical_ucrt_for_version == "1.10.1"
            and _bundle_version(dist) == allow_historical_ucrt_for_version
            and len(forbidden_ucrt) == 46
        )
        if not historical_exception:
            errors.append(
                f"{dist} contains OS-provided app-local UCRT/API-set payloads: "
                + ", ".join(forbidden_ucrt)
            )

    # Qt uses Windows' ICU C ABI. An unrelated ICU collected from build PATH
    # can export different symbols under the same DLL name and break startup.
    bundled_system_icu = sorted(
        path.relative_to(dist).as_posix()
        for path in dist.rglob("*")
        if path.is_file() and path.name.casefold() in {"icu.dll", "icuuc.dll", "icuin.dll"}
    )
    if bundled_system_icu:
        errors.append(f"{dist} contains app-local Windows ICU: " + ", ".join(bundled_system_icu))

    for plugin in ("qpdf.dll", "qsvg.dll"):
        if (dist / "_internal/PySide6/plugins/imageformats" / plugin).exists():
            errors.append(f"{dist} contains unused image plugin without its Qt module: {plugin}")

    # These modules are covered by the selected qtbase, qtdeclarative and
    # qtmultimedia sources and notices. New transitive modules need an explicit
    # dependency/license review.
    selected_qt_dlls = {
        "qt6core.dll", "qt6gui.dll", "qt6widgets.dll",
        "qt6network.dll", "qt6multimedia.dll", "qt6opengl.dll",
        "qt6qml.dll", "qt6qmlmeta.dll", "qt6qmlmodels.dll",
        "qt6qmlworkerscript.dll", "qt6quick.dll", "qt6quickwidgets.dll",
        "qt6quickcontrols2.dll", "qt6quickcontrols2impl.dll",
        "qt6quickcontrols2basic.dll", "qt6quickcontrols2basicstyleimpl.dll",
        "qt6quicktemplates2.dll", "qt6quicklayouts.dll", "qt6quickeffects.dll",
        # QtQuick.Dialogs' FileDialog and, for Qt's own picker, its folder model.
        "qt6quickdialogs2.dll", "qt6quickdialogs2quickimpl.dll", "qt6quickdialogs2utils.dll",
        "qt6labsfolderlistmodel.dll",
    }
    for module in (dist / "_internal/PySide6").glob("Qt6*.dll"):
        if module.name.casefold() not in selected_qt_dlls:
            errors.append(f"{dist} contains an unselected Qt module: {module.name}")
    if (dist / "_internal/PySide6/plugins/qmltooling").exists():
        errors.append(f"{dist} contains the unused QML debugging plugins")
    virtual_keyboard = dist / "_internal/PySide6/plugins/platforminputcontexts/qtvirtualkeyboardplugin.dll"
    if virtual_keyboard.exists():
        errors.append(f"{dist} contains an unselected Qt module plugin: {virtual_keyboard.name}")

    removed_payloads = sorted(
        relative_path
        for relative_path in (
            *(path.as_posix() for path in UNUSED_QT_PLUGIN_PATHS),
            *SCIPY_BUNDLE_DIRS,
        )
        if (dist / relative_path).exists()
    )
    if removed_payloads:
        errors.append(
            f"{dist} contains payload removed from the bundle: "
            + ", ".join(removed_payloads)
        )

    errors.extend(_check_bundle_identity(dist))

    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-only",
        action="store_true",
        help="Check packaging source files without requiring a built dist/AudioForge bundle.",
    )
    parser.add_argument(
        "--dist",
        type=Path,
        help="validate this extracted bundle instead of dist/AudioForge",
    )
    parser.add_argument(
        "--allow-historical-ucrt-for-version",
        choices=("1.10.1",),
        help=(
            "qualification-only exception for the exact historical v1.10.1 "
            "bundle's 46 inert app-local UCRT/API-set files"
        ),
    )
    args = parser.parse_args()

    errors = check_source_packaging()
    if not args.source_only:
        errors.extend(
            check_dist_bundle(
                args.dist.resolve() if args.dist else None,
                allow_historical_ucrt_for_version=(
                    args.allow_historical_ucrt_for_version
                ),
            )
        )

    if errors:
        print("Package smoke check failed:")
        for error in errors:
            print(f"  {error}")
        return 1

    print("Package smoke check passed")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Package smoke check crashed: {exc}", file=sys.stderr)
        raise SystemExit(1)
