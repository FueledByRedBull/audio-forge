"""Verify local binary/model assets against release-assets.json."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.parse
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Mapping


REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "release-assets.json"
HEX_SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")
PINNED_ARCHIVE_STATUS = "verified-upstream-archive"
DERIVED_MODEL_STATUS = "derived-upstream-model"
PINNED_ARCHIVE_HOSTS = frozenset({"api.nuget.org"})
RAW_GITHUB_HOSTS = frozenset({"raw.githubusercontent.com"})
KNOWN_ORIGIN_STATUSES = frozenset(
    {
        PINNED_ARCHIVE_STATUS,
        DERIVED_MODEL_STATUS,
        "verified-upstream-git-blob",
        "pinned-upstream-model",
    }
)
BLOCKED_ORIGIN_STATUSES = frozenset(
    {
        "inherited-binary-build-identity-unresolved",
        "license-restricted",
        "proprietary",
        "distribution-blocked",
    }
)
KNOWN_ORIGIN_STATUSES |= BLOCKED_ORIGIN_STATUSES
# Entries without a platform ship everywhere (models); native libraries name one.
ASSET_PLATFORMS = frozenset({"windows", "linux"})


def current_asset_platform() -> str:
    if sys.platform == "win32":
        return "windows"
    if sys.platform.startswith("linux"):
        return "linux"
    raise RuntimeError(f"unsupported release asset platform: {sys.platform}")


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@dataclass(frozen=True)
class AssetManifest:
    """Validated release manifest entries shared by live asset consumers."""

    fallback_release_tag: str | None
    assets: tuple[dict[str, Any], ...]
    entries: dict[str, dict[str, Any]]


def load_asset_manifest(
    path: Path = MANIFEST_PATH,
    *,
    require_assets: bool = True,
    require_metadata: bool = False,
    platform: str | None = None,
) -> AssetManifest:
    """Load and validate the live release asset manifest once.

    Every entry is validated, but ``assets`` and ``entries`` hold only the
    entries for ``platform`` (default: the running platform) plus the
    platform-neutral ones.
    """
    platform = platform or current_asset_platform()

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"manifest could not be read: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError("manifest root must be an object")

    errors: list[str] = []
    fallback_tag = raw.get("fallback_release_tag")
    if fallback_tag is not None and (
        not isinstance(fallback_tag, str) or not fallback_tag.startswith("v") or not fallback_tag[1:]
    ):
        errors.append("fallback_release_tag must be a non-empty v-prefixed string")

    raw_assets = raw.get("assets")
    if not isinstance(raw_assets, list):
        errors.append("manifest must contain an assets list")
        raw_assets = []
    elif require_assets and not raw_assets:
        errors.append("manifest must contain a non-empty assets list")

    entries: dict[str, dict[str, Any]] = {}
    seen_paths: set[str] = set()
    bundle_paths: dict[str, str] = {}
    validated_assets: list[dict[str, Any]] = []
    for index, asset in enumerate(raw_assets):
        if not isinstance(asset, dict):
            errors.append(f"assets[{index}] must be an object")
            continue
        raw_path = asset.get("path")
        if not isinstance(raw_path, str) or not raw_path:
            errors.append(f"assets[{index}].path is required")
            continue
        normalized_path = raw_path.replace("\\", "/")
        if path_error := _validate_manifest_path(raw_path, "asset path"):
            errors.append(path_error)
        if normalized_path in seen_paths:
            errors.append(f"manifest repeats asset path {raw_path}")
        asset_platform = asset.get("platform")
        if asset_platform is not None and asset_platform not in ASSET_PLATFORMS:
            errors.append(
                f"{raw_path}: platform must be one of {sorted(ASSET_PLATFORMS)}"
            )

        raw_bundle_path = asset.get("bundle_path")
        normalized_bundle_path: str | None = None
        if raw_bundle_path is not None:
            if not isinstance(raw_bundle_path, str) or not raw_bundle_path:
                errors.append(f"{raw_path}: bundle_path must be a non-empty string")
            else:
                normalized_bundle_path = raw_bundle_path.replace("\\", "/")
                if path_error := _validate_manifest_path(raw_bundle_path, "asset bundle_path"):
                    errors.append(path_error)
                previous = bundle_paths.get(normalized_bundle_path)
                if previous is not None:
                    errors.append(
                        f"manifest repeats bundle_path {raw_bundle_path} for {previous} and {raw_path}"
                    )

        expected_sha = asset.get("sha256")
        if not isinstance(expected_sha, str) or not HEX_SHA256.fullmatch(expected_sha):
            errors.append(f"{raw_path}: manifest sha256 must be a 64-character hex string")

        expected_size = asset.get("size")
        if expected_size is not None and (
            type(expected_size) is not int or expected_size <= 0
        ):
            errors.append(f"{raw_path}: manifest size must be a positive integer")

        for field in ("source", "license"):
            value = asset.get(field)
            if value is not None and (not isinstance(value, str) or not value):
                errors.append(f"{raw_path}: manifest {field} must be a non-empty string")
            elif require_metadata and not isinstance(value, str):
                errors.append(f"{raw_path}: manifest {field} is required")

        origin = asset.get("origin")
        if origin is not None:
            if not isinstance(origin, dict):
                errors.append(f"{raw_path}: origin must be an object")
            else:
                status = origin.get("status")
                if not isinstance(status, str) or not status:
                    errors.append(f"{raw_path}: origin.status must be a non-empty string")
                elif status not in KNOWN_ORIGIN_STATUSES:
                    errors.append(f"{raw_path}: unsupported origin.status {status!r}")
                if status == PINNED_ARCHIVE_STATUS:
                    errors.extend(_verify_pinned_archive_metadata(asset, raw_path))
                elif status == DERIVED_MODEL_STATUS:
                    errors.extend(_verify_derived_model_metadata(asset, raw_path))

        seen_paths.add(normalized_path)
        if asset_platform is not None and asset_platform != platform:
            continue
        if normalized_path not in entries:
            entries[normalized_path] = asset
        if normalized_bundle_path is not None and normalized_bundle_path not in bundle_paths:
            bundle_paths[normalized_bundle_path] = raw_path
        validated_assets.append(asset)

    if errors:
        raise ValueError("manifest validation failed: " + "; ".join(errors))
    return AssetManifest(
        fallback_release_tag=fallback_tag if isinstance(fallback_tag, str) else None,
        assets=tuple(validated_assets),
        entries=entries,
    )


def _validate_manifest_path(raw_path: str, field_name: str) -> str | None:
    local_path = Path(raw_path)
    posix_path = PurePosixPath(raw_path.replace("\\", "/"))
    windows_path = PureWindowsPath(raw_path)
    if (
        local_path.is_absolute()
        or posix_path.is_absolute()
        or windows_path.is_absolute()
        or bool(windows_path.drive)
        or bool(windows_path.root)
    ):
        return f"{field_name} must be repository-relative, got absolute path {raw_path}"
    if ".." in posix_path.parts or ".." in windows_path.parts:
        return f"{field_name} must not contain '..' traversal, got {raw_path}"
    return None


def _read_json(path: Path, label: str) -> tuple[dict[str, Any] | None, str | None]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, f"{label}: could not read JSON: {exc}"
    if not isinstance(raw, dict):
        return None, f"{label}: JSON root must be an object"
    return raw, None


def _is_trusted_https_url(url: str, hosts: frozenset[str]) -> bool:
    parsed = urllib.parse.urlsplit(url)
    return (
        parsed.scheme == "https"
        and parsed.hostname in hosts
        and parsed.username is None
        and parsed.password is None
        and parsed.port in {None, 443}
        and not parsed.fragment
    )


def _verify_pinned_archive_metadata(asset: dict[str, Any], raw_path: str) -> list[str]:
    origin = asset.get("origin")
    if not isinstance(origin, dict):
        return [f"{raw_path}: pinned archive asset must contain an origin object"]
    errors: list[str] = []
    source = asset.get("source")
    if not isinstance(source, str) or not source:
        errors.append(f"{raw_path}: pinned archive asset must declare source URL")
    elif not _is_trusted_https_url(source, PINNED_ARCHIVE_HOSTS):
        errors.append(f"{raw_path}: pinned archive source URL is not trusted NuGet HTTPS")
    archive_sha = origin.get("archive_sha256")
    if not isinstance(archive_sha, str) or not HEX_SHA256.fullmatch(archive_sha):
        errors.append(f"{raw_path}: pinned archive SHA-256 is invalid")
    archive_size = origin.get("archive_size")
    if type(archive_size) is not int or archive_size <= 0:
        errors.append(f"{raw_path}: pinned archive byte count is invalid")
    archive_member = origin.get("archive_member")
    if not isinstance(archive_member, str) or not archive_member:
        errors.append(f"{raw_path}: pinned archive member is missing")
    elif path_error := _validate_manifest_path(archive_member, "pinned archive member"):
        errors.append(path_error)
    runtime = origin.get("runtime")
    if not isinstance(runtime, str) or "cpu-only" not in runtime.casefold():
        errors.append(f"{raw_path}: pinned archive must explicitly declare CPU-only runtime")
    return errors


def _verify_derived_model_metadata(asset: dict[str, Any], raw_path: str) -> list[str]:
    origin = asset.get("origin")
    if not isinstance(origin, dict):
        return [f"{raw_path}: derived model asset must contain an origin object"]
    errors: list[str] = []
    source = asset.get("source")
    if not isinstance(source, str) or not source:
        errors.append(f"{raw_path}: derived model asset must declare source URL")
    elif not _is_trusted_https_url(source, RAW_GITHUB_HOSTS):
        errors.append(
            f"{raw_path}: derived model source URL is not trusted raw.githubusercontent.com HTTPS"
        )
    upstream_sha = origin.get("upstream_sha256")
    if not isinstance(upstream_sha, str) or not HEX_SHA256.fullmatch(upstream_sha):
        errors.append(f"{raw_path}: derived model upstream_sha256 must be a 64-character hex string")
    upstream_size = origin.get("upstream_size")
    if type(upstream_size) is not int or upstream_size <= 0:
        errors.append(f"{raw_path}: derived model upstream_size must be a positive integer")
    builder = origin.get("builder")
    if not isinstance(builder, str) or not builder:
        errors.append(f"{raw_path}: derived model asset must declare origin.builder")
    elif path_error := _validate_manifest_path(builder, "derived model builder"):
        errors.append(path_error)
    if type(origin.get("quantize_decoders_qint8")) is not bool:
        errors.append(f"{raw_path}: derived model quantize_decoders_qint8 must be a boolean")
    return errors


def verify_assets(
    manifest_path: Path = MANIFEST_PATH,
    selected_paths: set[str] | None = None,
    *,
    staged_paths: Mapping[str, Path] | None = None,
) -> list[str]:
    try:
        manifest = load_asset_manifest(manifest_path)
    except ValueError as exc:
        return [str(exc)]

    errors: list[str] = []
    normalized_selected = (
        {path.replace("\\", "/") for path in selected_paths}
        if selected_paths is not None
        else None
    )
    seen_selected: set[str] = set()
    for asset in manifest.assets:
        raw_path = asset.get("path")
        assert isinstance(raw_path, str) and raw_path
        normalized_path = raw_path.replace("\\", "/")
        if normalized_selected is not None and normalized_path not in normalized_selected:
            continue
        if normalized_selected is not None:
            seen_selected.add(normalized_path)

        path = (staged_paths or {}).get(normalized_path, REPO_ROOT / normalized_path)
        if not path.is_file():
            errors.append(f"{raw_path}: missing")
            continue

        origin = asset.get("origin")
        if isinstance(origin, dict) and origin.get("status") in BLOCKED_ORIGIN_STATUSES:
            errors.append(f"{raw_path}: origin status is not releasable")
            continue
        if isinstance(origin, dict) and origin.get("status") == DERIVED_MODEL_STATUS:
            builder = origin.get("builder")
            if isinstance(builder, str) and not (REPO_ROOT / builder.replace("\\", "/")).is_file():
                errors.append(f"{raw_path}: derived model builder is missing: {builder}")
        expected_size = asset.get("size")
        if type(expected_size) is int and path.stat().st_size != expected_size:
            errors.append(
                f"{raw_path}: size mismatch, expected {expected_size}, got {path.stat().st_size}"
            )
        expected_sha = asset.get("sha256")
        assert isinstance(expected_sha, str) and HEX_SHA256.fullmatch(expected_sha)

        actual_sha = sha256_file(path)
        if actual_sha.lower() != expected_sha.lower():
            errors.append(f"{raw_path}: sha256 mismatch, expected {expected_sha}, got {actual_sha}")

    if normalized_selected is not None:
        for missing_path in sorted(normalized_selected - seen_selected):
            errors.append(f"{missing_path}: manifest entry missing")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=MANIFEST_PATH,
        help="Path to release asset manifest.",
    )
    args = parser.parse_args()

    errors = verify_assets(args.manifest.resolve())
    if errors:
        print("Release asset verification failed:")
        for error in errors:
            print(f"  {error}")
        return 1

    print("Release assets verified")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Release asset verification crashed: {exc}", file=sys.stderr)
        raise SystemExit(1)
