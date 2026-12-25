from __future__ import annotations

import argparse
import re
import shutil
import sysconfig
from pathlib import Path


def is_app_local_system_ucrt(path: Path) -> bool:
    """Return whether *path* is an OS-provided UCRT/API-set forwarder."""

    name = path.name.casefold()
    return name == "ucrtbase.dll" or (
        name.startswith("api-ms-win-") and name.endswith(".dll")
    )


# The FFmpeg libraries carry their soname version (avcodec-61.dll), which
# changes with the PySide6 release, so the family is matched by pattern.
_UNUSED_FFMPEG_PAYLOAD = re.compile(
    r"(?:(?:avcodec|avdevice|avfilter|avformat|avutil|postproc|swresample|swscale)-\d+"
    r"|ffmpegmediaplugin)\.dll"
)


def is_unused_ffmpeg_payload(path: Path) -> bool:
    """Return whether *path* belongs to the unused Qt FFmpeg backend."""

    return _UNUSED_FFMPEG_PAYLOAD.fullmatch(path.name.casefold()) is not None


_UNUSED_QTMULTIMEDIA_PAYLOAD = re.compile(
    r"(?:qt6multimedia|qtmultimedia|windowsmediaplugin).*\.(?:dll|pyd)"
)


def is_unused_qtmultimedia_payload(path: Path) -> bool:
    """Return whether *path* belongs to retired QtMultimedia payload."""

    return _UNUSED_QTMULTIMEDIA_PAYLOAD.fullmatch(path.name.casefold()) is not None


def is_unused_pywin32_payload(path: Path) -> bool:
    """Return whether *path* belongs to retired runtime pywin32 (COM/Pythoncom)."""

    name = path.name.casefold()
    if name.startswith(("pythoncom", "pywintypes", "win32com", "win32timezone")):
        return True
    return any(part.casefold() in {"win32com", "win32comext"} for part in path.parts)


_UNUSED_WINDOWS_OPENSSL_PAYLOAD = re.compile(
    r"(?:lib(?:ssl|crypto)-[^/\\]+\.dll|_(?:ssl|hashlib)(?:\.[^/\\]+)?\.pyd)"
)


def is_unused_windows_openssl_payload(path: Path) -> bool:
    """Return whether *path* is bundled OpenSSL/Python SSL, unused on Windows (Qt uses Schannel)."""

    return _UNUSED_WINDOWS_OPENSSL_PAYLOAD.fullmatch(path.name.casefold()) is not None


def _expected_extension_name() -> str:
    return "mic_eq_core" + str(sysconfig.get_config_var("EXT_SUFFIX") or ".pyd")


def missing_expected_payload(bundle_root: Path, removed: list[Path]) -> list[str]:
    """Return what a PyInstaller bundle must have held, and no longer does.

    A pruning pass that lost the native extension means the bundle layout
    changed, not that the bundle is clean.
    """

    del removed
    missing: list[str] = []
    packaged_extension_dir = bundle_root / "_internal" / "mic_eq"
    if not packaged_extension_dir.is_dir():
        missing.append("_internal/mic_eq")
    elif not (packaged_extension_dir / _expected_extension_name()).is_file():
        missing.append(f"_internal/mic_eq/{_expected_extension_name()}")
    return missing


# Kept on purpose: platforms qwindows/qoffscreen/qminimal, imageformats/qico,
# and styles/qmodernwindowsstyle.
UNUSED_QT_PLUGIN_PATHS = (
    Path("_internal/PySide6/plugins/platforms/qdirect2d.dll"),
    Path("_internal/PySide6/plugins/multimedia"),
    Path("_internal/PySide6/plugins/imageformats/qgif.dll"),
    Path("_internal/PySide6/plugins/imageformats/qicns.dll"),
    Path("_internal/PySide6/plugins/imageformats/qjpeg.dll"),
    Path("_internal/PySide6/plugins/imageformats/qtga.dll"),
    Path("_internal/PySide6/plugins/imageformats/qtiff.dll"),
    Path("_internal/PySide6/plugins/imageformats/qwbmp.dll"),
    Path("_internal/PySide6/plugins/imageformats/qwebp.dll"),
    # Update checks use Qt Network over Windows' Schannel (qschannelbackend.dll).
    Path("_internal/PySide6/plugins/tls/qopensslbackend.dll"),
    Path("_internal/PySide6/plugins/tls/qcertonlybackend.dll"),
    Path("_internal/PySide6/plugins/generic/qtuiotouchplugin.dll"),
    Path("_internal/PySide6/plugins/networkinformation/qnetworklistmanager.dll"),
)


def prune_bundle(bundle_root: Path) -> list[Path]:
    removed: list[Path] = []
    translations_dir = bundle_root / "_internal" / "PySide6" / "translations"
    if translations_dir.exists():
        shutil.rmtree(translations_dir)
        print(f"Pruned Qt translations: {translations_dir}")

    packaged_extension_dir = bundle_root / "_internal" / "mic_eq"
    duplicate_extension_dir = bundle_root / "_internal" / "mic_eq_core"
    expected_name = _expected_extension_name()
    for candidate in sorted(packaged_extension_dir.glob("mic_eq_core*.pyd")):
        if candidate.is_file() and candidate.name != expected_name:
            candidate.unlink()
            removed.append(candidate.relative_to(bundle_root))
            print(f"Removed foreign Python ABI extension: {candidate}")
    has_packaged_extension = (packaged_extension_dir / expected_name).is_file()
    if has_packaged_extension and duplicate_extension_dir.exists():
        shutil.rmtree(duplicate_extension_dir)
        print(f"Removed duplicate native extension payload: {duplicate_extension_dir}")

    # AudioForge supports Windows 10/11. On those systems the UCRT in the
    # system directory is always used, even when an application-local copy is
    # present. PyInstaller collection can vary by runner image, so remove this
    # OS payload deterministically rather than allowing host-dependent bundles.
    for candidate in sorted(
        (path for path in bundle_root.rglob("*") if path.is_file()),
        key=lambda path: path.as_posix().casefold(),
    ):
        if is_app_local_system_ucrt(candidate):
            candidate.unlink()
            removed.append(candidate.relative_to(bundle_root))
            print(f"Removed system UCRT/API-set payload: {candidate}")
        elif is_unused_ffmpeg_payload(candidate):
            # AudioForge no longer uses QtMultimedia; FFmpeg backend and codec
            # DLLs are never used by the application.
            candidate.unlink()
            removed.append(candidate.relative_to(bundle_root))
            print(f"Removed unused FFmpeg payload: {candidate}")
        elif is_unused_qtmultimedia_payload(candidate):
            # AudioForge retired QtMultimedia in favor of Rust-side audio playback.
            candidate.unlink()
            removed.append(candidate.relative_to(bundle_root))
            print(f"Removed retired QtMultimedia payload: {candidate}")
        elif is_unused_pywin32_payload(candidate):
            # pywin32 is dev/MSI-smoke only and must not ship in the app bundle.
            candidate.unlink()
            removed.append(candidate.relative_to(bundle_root))
            print(f"Removed retired pywin32 payload: {candidate}")
        elif is_unused_windows_openssl_payload(candidate):
            # Windows update checks use Qt Network over Schannel, not bundled OpenSSL.
            candidate.unlink()
            removed.append(candidate.relative_to(bundle_root))
            print(f"Removed unused Windows OpenSSL payload: {candidate}")

    for relative_path in (
        # AudioForge requires Windows 10 1809+ where Qt Quick 6 uses Direct3D 11
        # (with Windows' built-in D3D11 WARP software fallback), not Mesa OpenGL.
        Path("_internal/PySide6/opengl32sw.dll"),
        Path("_internal/PySide6/Qt6Pdf.dll"),
        Path("_internal/PySide6/Qt6Svg.dll"),
        Path("_internal/PySide6/QtPdf.pyd"),
        Path("_internal/PySide6/QtPdfWidgets.pyd"),
        Path("_internal/PySide6/plugins/iconengines/qsvgicon.dll"),
        Path("_internal/PySide6/plugins/imageformats/qsvg.dll"),
        Path("_internal/PySide6/plugins/imageformats/qpdf.dll"),
        # QtGui's broad plugin collection pulls in the unused GPL-only virtual
        # keyboard. Windows supplies native input.
        Path("_internal/PySide6/plugins/platforminputcontexts/qtvirtualkeyboardplugin.dll"),
        Path("_internal/PySide6/Qt6VirtualKeyboard.dll"),
        # QML debugger and profiler plugins come with the Qt Quick modules.
        # The application never enables them, and one needs Qt Quick 3D.
        Path("_internal/PySide6/plugins/qmltooling"),
        Path("_internal/PySide6/Qt6Quick3DUtils.dll"),
        Path("_internal/PySide6/Qt6Multimedia.dll"),
        Path("_internal/PySide6/QtMultimedia.pyd"),
        Path("_internal/PySide6/Qt6MultimediaWidgets.dll"),
        Path("_internal/PySide6/QtMultimediaWidgets.pyd"),
        Path("_internal/Pythonwin"),
        Path("_internal/win32com"),
        Path("_internal/win32comext"),
        *UNUSED_QT_PLUGIN_PATHS,
    ):
        candidate = bundle_root / relative_path
        if candidate.exists():
            if candidate.is_dir():
                shutil.rmtree(candidate)
            else:
                candidate.unlink()
            print(f"Removed unused bundled payload: {candidate}")
    return removed


def main() -> int:
    parser = argparse.ArgumentParser(description="Prune unused payload from a bundled AudioForge app.")
    parser.add_argument("bundle_root", type=Path, help="Path to dist/AudioForge")
    args = parser.parse_args()
    bundle_root = args.bundle_root.resolve()
    if not (bundle_root / "AudioForge.exe").is_file() or not (bundle_root / "_internal").is_dir():
        parser.error(f"{bundle_root} is not an AudioForge bundle (no AudioForge.exe and _internal)")
    missing = missing_expected_payload(bundle_root, prune_bundle(bundle_root))
    if missing:
        parser.exit(1, f"{parser.prog}: the bundle lacks {'; '.join(missing)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
