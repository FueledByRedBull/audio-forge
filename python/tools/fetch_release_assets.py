"""Download verified release runtime assets into the local workspace."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import urllib.parse
import zipfile
from pathlib import Path
from pathlib import PurePosixPath, PureWindowsPath
from typing import Mapping, TypedDict

from bounded_download import download
from verify_release_assets import (
    DERIVED_MODEL_STATUS,
    PINNED_ARCHIVE_HOSTS,
    PINNED_ARCHIVE_STATUS,
    RAW_GITHUB_HOSTS,
    AssetManifest,
    load_asset_manifest,
    verify_assets,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "release-assets.json"
DIRECT_DOWNLOAD_MAX_BYTES = 32 * 1024 * 1024
SILERO_MODEL_PATH = "models/silero_vad.onnx"


class AssetPlan(TypedDict):
    name: str
    destination: Path
    archive_path: Path
    pinned_archive: bool
    derived_model: bool
    direct_url: str | None


def _default_asset_source_tag() -> str:
    try:
        manifest = load_asset_manifest(MANIFEST_PATH, require_assets=False)
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc
    tag = manifest.fallback_release_tag
    if tag is None:
        raise RuntimeError(
            "release-assets.json must define a non-empty fallback_release_tag"
        )
    return tag


def _manifest_assets(
    manifest: AssetManifest,
    *,
    only_cpu_runtime: bool,
    only_silero_model: bool = False,
    only_deepfilter_models: bool = False,
) -> list[AssetPlan]:
    assets: list[AssetPlan] = []
    for entry in manifest.assets:
        raw_path = entry["path"]
        assert isinstance(raw_path, str)
        origin = entry.get("origin")
        status = origin.get("status") if isinstance(origin, dict) else None
        is_cpu_runtime = raw_path.startswith("target/onnxruntime-cpu/lib/")
        is_derived_model = status == DERIVED_MODEL_STATUS
        if only_cpu_runtime and not is_cpu_runtime:
            continue
        if only_silero_model and raw_path != SILERO_MODEL_PATH:
            continue
        if only_deepfilter_models and not is_derived_model:
            continue
        destination = Path(raw_path)
        assets.append(
            {
                "name": destination.name,
                "destination": destination,
                "archive_path": Path("_internal") / destination,
                "pinned_archive": status == PINNED_ARCHIVE_STATUS,
                "derived_model": is_derived_model,
                "direct_url": (
                    entry.get("source")
                    if status == "pinned-upstream-model"
                    else None
                ),
            }
        )
    if only_cpu_runtime and not assets:
        raise RuntimeError(
            "release-assets.json contains no pinned CPU ONNX Runtime assets"
        )
    if only_silero_model and not assets:
        raise RuntimeError(f"release-assets.json contains no {SILERO_MODEL_PATH} entry")
    if only_deepfilter_models and not assets:
        raise RuntimeError(
            "release-assets.json contains no derived DeepFilterNet model entries"
        )
    return assets


def _derived_model_entry(
    asset: Mapping[str, object], entries: dict[str, dict[str, object]]
) -> dict[str, object] | None:
    manifest_entry = entries.get(str(asset["destination"]).replace("\\", "/"))
    if not manifest_entry:
        return None
    origin = manifest_entry.get("origin")
    if isinstance(origin, dict) and origin.get("status") == DERIVED_MODEL_STATUS:
        return manifest_entry
    return None


def _kept_existing(asset: Mapping[str, object], *, force: bool) -> bool:
    """Whether the asset is already installed and passes its manifest check.

    An existing file that fails the check is fetched again like a missing one.
    """
    destination = REPO_ROOT / str(asset["destination"])
    if force or not destination.exists():
        return False
    errors = verify_assets(
        MANIFEST_PATH, selected_paths={str(asset["destination"]).replace("\\", "/")}
    )
    if errors:
        print(f"Replacing existing {destination.relative_to(REPO_ROOT)}: {errors[0]}")
    return not errors


def _run(command: list[str], *, capture: bool = False) -> str:
    kwargs = {
        "cwd": REPO_ROOT,
        "check": True,
        "text": True,
    }
    if capture:
        kwargs["stdout"] = subprocess.PIPE
        kwargs["stderr"] = subprocess.PIPE
    completed = subprocess.run(command, **kwargs)
    return completed.stdout if capture else ""


def _find_7z() -> str:
    candidate = Path("C:/Program Files/7-Zip/7z.exe")
    if candidate.exists():
        return str(candidate)
    seven_zip = shutil.which("7z")
    if seven_zip:
        return seven_zip
    raise RuntimeError("7-Zip was not found. Install 7-Zip or add 7z to PATH.")


def _release_asset_names(tag: str, repo: str) -> set[str]:
    output = _run(
        ["gh", "release", "view", tag, "--repo", repo, "--json", "assets", "--jq", ".assets[].name"],
        capture=True,
    )
    return {line.strip() for line in output.splitlines() if line.strip()}


def _download_asset(tag: str, repo: str, pattern: str, destination_dir: Path) -> None:
    _run(
        [
            "gh",
            "release",
            "download",
            tag,
            "--repo",
            repo,
            "--pattern",
            pattern,
            "--dir",
            str(destination_dir),
            "--clobber",
        ]
    )


def _download_direct_url(url: str, destination: Path) -> None:
    # Redirects are refused and callers hash-verify the download.
    download(
        url,
        destination,
        hosts=RAW_GITHUB_HOSTS,
        max_bytes=DIRECT_DOWNLOAD_MAX_BYTES,
        timeout=60,
        refusal="direct release assets must use trusted raw.githubusercontent.com HTTPS",
        too_large=f"direct release asset exceeded {DIRECT_DOWNLOAD_MAX_BYTES} bytes",
    )


_PINNED_ARCHIVE_REFUSAL = "pinned runtime archives must use the trusted NuGet HTTPS host"


def _manifest_pinned_archive_entry(
    asset: Mapping[str, object], entries: dict[str, dict[str, object]]
) -> dict[str, object] | None:
    if not asset.get("pinned_archive"):
        return None
    raw_destination = str(asset["destination"]).replace("\\", "/")
    entry = entries.get(raw_destination)
    if entry is None:
        raise RuntimeError(f"Pinned archive manifest entry is missing: {raw_destination}")
    origin = entry.get("origin")
    if not isinstance(origin, dict) or origin.get("status") != PINNED_ARCHIVE_STATUS:
        raise RuntimeError(
            f"{raw_destination} must declare origin.status={PINNED_ARCHIVE_STATUS}"
        )
    return entry


def _download_pinned_archive(
    manifest_entry: dict[str, object], temporary: Path, cache: dict[str, Path]
) -> Path:
    origin = manifest_entry.get("origin")
    if not isinstance(origin, dict):
        raise RuntimeError("Pinned archive entry has no origin object")
    raw_url = origin.get("archive_url") or manifest_entry.get("source")
    expected_sha = origin.get("archive_sha256")
    expected_size = origin.get("archive_size")
    if (
        not isinstance(raw_url, str)
        or not raw_url
        or not isinstance(expected_sha, str)
        or not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha)
        or type(expected_size) is not int
        or expected_size <= 0
    ):
        raise RuntimeError("Pinned archive entry has invalid URL, SHA-256, or byte count")
    cache_key = f"{raw_url}|{expected_sha.lower()}|{expected_size}"
    if cache_key in cache:
        return cache[cache_key]

    filename = Path(urllib.parse.urlsplit(raw_url).path).name
    if not filename:
        raise RuntimeError("Pinned archive URL has no filename")
    archive_path = temporary / filename
    staged_path = temporary / f".{filename}.{os.getpid()}.part"
    try:
        byte_count, actual_sha = download(
            raw_url,
            staged_path,
            hosts=PINNED_ARCHIVE_HOSTS,
            max_bytes=expected_size,
            timeout=120,
            refusal=_PINNED_ARCHIVE_REFUSAL,
            too_large=f"Pinned archive exceeded its declared size of {expected_size} bytes",
            follow_redirects=True,
            exclusive=True,
        )
        if byte_count != expected_size or actual_sha.lower() != expected_sha.lower():
            raise RuntimeError(
                f"Pinned archive verification failed: expected {expected_size} bytes/{expected_sha}, "
                f"got {byte_count} bytes/{actual_sha}"
            )
        staged_path.replace(archive_path)
    finally:
        staged_path.unlink(missing_ok=True)
    cache[cache_key] = archive_path
    return archive_path


def _normalise_zip_member(name: str) -> str:
    if "\x00" in name:
        raise RuntimeError("ZIP archive contains a NUL byte in a member path")
    portable = name.replace("\\", "/")
    posix = PurePosixPath(portable)
    windows = PureWindowsPath(portable)
    if (
        posix.is_absolute()
        or windows.is_absolute()
        or bool(windows.drive)
        or bool(windows.root)
        or ".." in posix.parts
        or ".." in windows.parts
    ):
        raise RuntimeError(f"ZIP archive contains an unsafe member path: {name!r}")
    parts = tuple(part for part in portable.split("/") if part not in {"", "."})
    if not parts:
        raise RuntimeError("ZIP archive contains an empty member path")
    return "/".join(parts)


def _extract_pinned_zip_member(
    archive_path: Path,
    extracted_root: Path,
    relative_member: str,
) -> Path:
    expected_member = _normalise_zip_member(relative_member)
    extracted_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        members: dict[str, zipfile.ZipInfo] = {}
        for info in archive.infolist():
            normalised = _normalise_zip_member(info.filename)
            mode = (info.external_attr >> 16) & 0xFFFF
            if stat.S_ISLNK(mode):
                raise RuntimeError(
                    f"ZIP archive contains a symlink member: {info.filename!r}"
                )
            if normalised in members:
                raise RuntimeError(f"ZIP archive contains duplicate member: {normalised}")
            members[normalised] = info
        info = members.get(expected_member)
        if info is None or info.is_dir():
            raise RuntimeError(
                f"Archive '{archive_path.name}' did not contain file '{expected_member}'."
            )
        target = extracted_root.joinpath(*expected_member.split("/"))
        if not target.resolve().is_relative_to(extracted_root.resolve()):
            raise RuntimeError(f"ZIP member escaped extraction root: {expected_member}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(info) as source, target.open("wb") as output:
            shutil.copyfileobj(source, output)
    return target


def _extract_archive_asset(
    archive_path: Path,
    extracted_root: Path,
    relative_asset_path: Path,
) -> Path:
    seven_zip = _find_7z()
    if not extracted_root.exists():
        extracted_root.mkdir(parents=True, exist_ok=True)
        _run([seven_zip, "x", str(archive_path), f"-o{extracted_root}", "-y"])

    extracted_asset = extracted_root / relative_asset_path
    if not extracted_asset.exists():
        raise RuntimeError(
            f"Archive '{archive_path.name}' did not contain '{relative_asset_path.as_posix()}'."
        )
    return extracted_asset


def _build_derived_model_asset(
    asset: Mapping[str, object],
    manifest_entry: dict[str, object],
    temporary: Path,
    *,
    keep_source_dir: Path | None = None,
) -> Path:
    origin = manifest_entry.get("origin")
    if not isinstance(origin, dict):
        raise RuntimeError(f"{asset['name']} derived model manifest entry has no origin object")
    raw_url = manifest_entry.get("source")
    upstream_sha = origin.get("upstream_sha256")
    upstream_size = origin.get("upstream_size")
    quantize = origin.get("quantize_decoders_qint8")
    if (
        not isinstance(raw_url, str)
        or not raw_url
        or not isinstance(upstream_sha, str)
        or not re.fullmatch(r"[0-9a-fA-F]{64}", upstream_sha)
        or type(upstream_size) is not int
        or upstream_size <= 0
        or type(quantize) is not bool
    ):
        raise RuntimeError(
            f"{asset['name']} derived model entry has invalid source, upstream hash/size, or quantize flag"
        )

    filename = Path(urllib.parse.urlsplit(raw_url).path).name
    if not filename:
        raise RuntimeError(f"{asset['name']} derived model source URL has no filename")
    tmp_tar = temporary / f"{asset['name']}.{filename}"
    byte_count, actual_sha = download(
        raw_url,
        tmp_tar,
        hosts=RAW_GITHUB_HOSTS,
        max_bytes=upstream_size,
        timeout=120,
        refusal="derived model upstream archives must use trusted raw.githubusercontent.com HTTPS",
        too_large=f"derived model upstream archive exceeded {upstream_size} bytes",
    )
    if byte_count != upstream_size or actual_sha.lower() != upstream_sha.lower():
        raise RuntimeError(
            f"{asset['name']} upstream archive verification failed: expected "
            f"{upstream_size} bytes/{upstream_sha}, got {byte_count} bytes/{actual_sha}"
        )

    if keep_source_dir is not None:
        keep_source_dir.mkdir(parents=True, exist_ok=True)
        _atomic_copy(tmp_tar, keep_source_dir / filename)

    import optimize_deepfilter_onnx

    blob, _meta = optimize_deepfilter_onnx.build_afdf_from_tar(
        tmp_tar, quantize_decoders_qint8=quantize
    )
    output = temporary / str(asset["name"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(blob)
    return output


def _ensure_derived_model_source_archive(
    asset: Mapping[str, object],
    manifest_entry: dict[str, object],
    temporary: Path,
    source_dir: Path,
) -> Path:
    origin = manifest_entry.get("origin")
    if not isinstance(origin, dict):
        raise RuntimeError(f"{asset['name']} derived model manifest entry has no origin object")
    raw_url = manifest_entry.get("source")
    upstream_sha = origin.get("upstream_sha256")
    upstream_size = origin.get("upstream_size")
    if (
        not isinstance(raw_url, str)
        or not raw_url
        or not isinstance(upstream_sha, str)
        or not re.fullmatch(r"[0-9a-fA-F]{64}", upstream_sha)
        or type(upstream_size) is not int
        or upstream_size <= 0
    ):
        raise RuntimeError(
            f"{asset['name']} derived model entry has invalid source or upstream hash/size"
        )
    filename = Path(urllib.parse.urlsplit(raw_url).path).name
    if not filename:
        raise RuntimeError(f"{asset['name']} derived model source URL has no filename")
    dest = source_dir / filename
    if dest.is_file() and dest.stat().st_size == upstream_size:
        with dest.open("rb") as fh:
            if hashlib.file_digest(fh, "sha256").hexdigest().lower() == upstream_sha.lower():
                return dest
    tmp_tar = temporary / f"keep.{asset['name']}.{filename}"
    byte_count, actual_sha = download(
        raw_url,
        tmp_tar,
        hosts=RAW_GITHUB_HOSTS,
        max_bytes=upstream_size,
        timeout=120,
        refusal="derived model upstream archives must use trusted raw.githubusercontent.com HTTPS",
        too_large=f"derived model upstream archive exceeded {upstream_size} bytes",
    )
    if byte_count != upstream_size or actual_sha.lower() != upstream_sha.lower():
        raise RuntimeError(
            f"{asset['name']} upstream archive verification failed: expected "
            f"{upstream_size} bytes/{upstream_sha}, got {byte_count} bytes/{actual_sha}"
        )
    source_dir.mkdir(parents=True, exist_ok=True)
    _atomic_copy(tmp_tar, dest)
    return dest


def _atomic_copy(source: Path, destination: Path) -> None:
    staged = destination.with_name(f".{destination.name}.copy-{os.getpid()}")
    try:
        if staged.exists():
            staged.unlink()
        shutil.copy2(source, staged)
        os.replace(staged, destination)
    finally:
        if staged.exists():
            staged.unlink()


def _install_verified_asset(
    source: Path, destination: Path, *,
    attestation: tuple[Path, Path] | None = None,
) -> None:
    relative = destination.relative_to(REPO_ROOT).as_posix()
    staged_paths = {relative: source}
    if attestation is not None:
        receipt, installed_receipt = attestation
        staged_paths[installed_receipt.relative_to(REPO_ROOT).as_posix()] = receipt
    errors = verify_assets(
        MANIFEST_PATH, selected_paths={relative}, staged_paths=staged_paths
    )
    if errors:
        raise RuntimeError("Staged asset failed verification:\n  " + "\n  ".join(errors))
    destination.parent.mkdir(parents=True, exist_ok=True)
    _atomic_copy(source, destination)
    if attestation is not None:
        receipt, installed_receipt = attestation
        installed_receipt.parent.mkdir(parents=True, exist_ok=True)
        _atomic_copy(receipt, installed_receipt)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download AudioForge runtime assets from a GitHub release."
    )
    parser.add_argument(
        "--release-tag",
        default=_default_asset_source_tag(),
        help=(
            "Published release used as a fallback for pinned assets. "
            "Defaults to release-assets.json fallback_release_tag."
        ),
    )
    parser.add_argument(
        "--repo",
        default="FueledByRedBull/audio-forge",
        help="GitHub repository in owner/name form.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite local assets even if destination files already exist.",
    )
    only = parser.add_mutually_exclusive_group()
    only.add_argument(
        "--only-cpu-runtime",
        "--only-onnxruntime",
        dest="only_cpu_runtime",
        action="store_true",
        help="Hydrate and verify only the pinned CPU ONNX Runtime files.",
    )
    only.add_argument(
        "--only-silero-model",
        action="store_true",
        help=f"Hydrate and verify only the pinned Silero VAD model ({SILERO_MODEL_PATH}).",
    )
    only.add_argument(
        "--only-deepfilter-models",
        action="store_true",
        help="Hydrate and verify only the derived DeepFilterNet3 AFDF models.",
    )
    parser.add_argument(
        "--keep-deepfilter-sources",
        action="store_true",
        help=(
            "Keep the verified upstream DeepFilterNet3 ONNX source archives under models/ "
            "so CI parity tests can compare upstream ONNX graphs against derived AFDF bundles."
        ),
    )
    args = parser.parse_args()

    try:
        manifest = load_asset_manifest(MANIFEST_PATH)
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc
    assets = _manifest_assets(
        manifest,
        only_cpu_runtime=args.only_cpu_runtime,
        only_silero_model=args.only_silero_model,
        only_deepfilter_models=args.only_deepfilter_models,
    )
    manifest_entries = manifest.entries
    kept = {
        str(asset["destination"])
        for asset in assets
        if _kept_existing(asset, force=args.force)
    }
    pending_release_assets = [
        asset
        for asset in assets
        if str(asset["destination"]) not in kept
        and not asset.get("direct_url")
        and _derived_model_entry(asset, manifest_entries) is None
        and _manifest_pinned_archive_entry(asset, manifest_entries) is None
    ]
    if pending_release_assets and shutil.which("gh") is None:
        raise RuntimeError("GitHub CLI 'gh' is required for release asset hydration.")
    asset_names = (
        _release_asset_names(args.release_tag, args.repo) if pending_release_assets else set()
    )
    archive_name = next(
        (name for name in sorted(asset_names) if name.startswith("AudioForge-") and name.endswith("-win64-ultra.7z")),
        None,
    )

    with tempfile.TemporaryDirectory(prefix="audioforge-release-assets-") as temp_dir_name:
        temp_dir = Path(temp_dir_name)
        extracted_root = temp_dir / "archive-extract"
        archive_path: Path | None = None
        pinned_archive_paths: dict[str, Path] = {}
        pinned_extracted_root = temp_dir / "pinned-archive-extract"

        for asset in assets:
            destination = REPO_ROOT / asset["destination"]
            derived_entry = _derived_model_entry(asset, manifest_entries)
            keep_source_dir = REPO_ROOT / "models" if args.keep_deepfilter_sources else None
            if str(asset["destination"]) in kept:
                print(f"Keeping verified {destination.relative_to(REPO_ROOT)}")
                if derived_entry is not None and keep_source_dir is not None:
                    kept_tar = _ensure_derived_model_source_archive(
                        asset, derived_entry, temp_dir, keep_source_dir
                    )
                    print(
                        f"Verified upstream source archive -> "
                        f"{kept_tar.relative_to(REPO_ROOT)}"
                    )
                continue

            if derived_entry is not None:
                source = _build_derived_model_asset(
                    asset, derived_entry, temp_dir, keep_source_dir=keep_source_dir
                )
                _install_verified_asset(source, destination)
                print(
                    f"Built {asset['name']} from pinned upstream archive -> "
                    f"{destination.relative_to(REPO_ROOT)}"
                )
                continue

            pinned_archive_entry = _manifest_pinned_archive_entry(asset, manifest_entries)
            if pinned_archive_entry is not None:
                origin = pinned_archive_entry["origin"]
                assert isinstance(origin, dict)
                archive_member = origin.get("archive_member")
                if not isinstance(archive_member, str) or not archive_member:
                    raise RuntimeError(
                        f"{asset['name']} pinned archive entry has no archive_member"
                    )
                archive = _download_pinned_archive(
                    pinned_archive_entry, temp_dir, pinned_archive_paths
                )
                source = _extract_pinned_zip_member(
                    archive, pinned_extracted_root, archive_member
                )
                _install_verified_asset(source, destination)
                print(
                    f"Installed {asset['name']} from pinned CPU ONNX Runtime archive -> "
                    f"{destination.relative_to(REPO_ROOT)}"
                )
                continue

            direct_url = asset.get("direct_url")
            if isinstance(direct_url, str) and direct_url:
                source = temp_dir / asset["name"]
                _download_direct_url(direct_url, source)
            elif asset["name"] in asset_names:
                _download_asset(args.release_tag, args.repo, asset["name"], temp_dir)
                source = temp_dir / asset["name"]
            else:
                if archive_name is None:
                    raise RuntimeError(
                        f"Release '{args.release_tag}' is missing raw asset '{asset['name']}' "
                        "and no release archive fallback is available."
                    )
                if archive_path is None:
                    _download_asset(args.release_tag, args.repo, archive_name, temp_dir)
                    archive_path = temp_dir / archive_name
                source = _extract_archive_asset(archive_path, extracted_root, asset["archive_path"])

            _install_verified_asset(source, destination)
            print(f"Installed {asset['name']} -> {destination.relative_to(REPO_ROOT)}")

    selected_paths = (
        {str(asset["destination"]).replace("\\", "/") for asset in assets}
        if args.only_cpu_runtime or args.only_silero_model or args.only_deepfilter_models
        else None
    )
    verification_errors = verify_assets(MANIFEST_PATH, selected_paths=selected_paths)
    if verification_errors:
        formatted_errors = "\n  ".join(verification_errors)
        raise RuntimeError(f"Downloaded assets failed verification:\n  {formatted_errors}")

    print("Release assets downloaded successfully.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"fetch_release_assets.py failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
