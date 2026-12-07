"""Bundle manifest, size comparison, and DeepFilter attestation contract helpers."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from verify_release_assets import sha256_file

# A file name goes into a Markdown table cell inside backticks.
_TABLE_CELL_ESCAPES = str.maketrans({"|": "&#124;", "`": "'", "\n": " ", "\r": " "})

DEEPFILTER_RECIPE_FILES = (
    "build_deepfilter.ps1",
    "build-support/deepfilter/Cargo.toml",
    "build-support/deepfilter/Cargo.lock",
    "build-support/deepfilter/capi.rs",
    "build-support/deepfilter/provenance.json",
    "models/DeepFilterNet3_onnx.tar.gz",
    "models/DeepFilterNet3_ll_onnx.tar.gz",
)
# build_deepfilter.py builds libdf.so from the same provenance for this target.
DEEPFILTER_LINUX_LIBRARY = "libdf.so"
DEEPFILTER_LINUX_TARGET = "x86_64-unknown-linux-gnu"
DEEPFILTER_LINUX_RECIPE_FILES = (
    *(
        "python/tools/build_deepfilter.py" if name == "build_deepfilter.ps1" else name
        for name in DEEPFILTER_RECIPE_FILES
    ),
    "python/tools/bounded_download.py",
)
DEEPFILTER_TEXT_RECIPE_SUFFIXES = frozenset({".json", ".lock", ".ps1", ".py", ".toml"})


def bundle_platform(bundle: Path) -> str:
    """``linux`` for the Linux onedir bundle, else ``windows``."""
    if not (bundle / "AudioForge.exe").is_file() and (bundle / "AudioForge").is_file():
        return "linux"
    return "windows"


def _relative_bundle_files(bundle: Path) -> list[Path]:
    files = [path for path in bundle.rglob("*") if path.is_file()]
    files.sort(key=lambda path: path.relative_to(bundle).as_posix().casefold())
    seen: set[str] = set()
    for path in files:
        relative = path.relative_to(bundle)
        normalized = relative.as_posix()
        if relative.is_absolute() or ".." in relative.parts or "\\" in normalized:
            raise ValueError(f"unsafe bundle path: {normalized}")
        folded = normalized.casefold()
        if folded in seen:
            raise ValueError(f"case-insensitive duplicate bundle path: {normalized}")
        seen.add(folded)
    return files


def build_bundle_manifest(bundle: Path) -> dict[str, Any]:
    bundle = bundle.resolve()
    if not bundle.is_dir():
        raise ValueError(f"bundle directory is missing: {bundle}")
    entries = [
        {
            "path": path.relative_to(bundle).as_posix(),
            "size": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in _relative_bundle_files(bundle)
    ]
    return {
        "schema_version": 1,
        "bundle_root": bundle.name,
        "file_count": len(entries),
        "total_bytes": sum(entry["size"] for entry in entries),
        "files": entries,
    }


def _bundle_component(path: str) -> str:
    relative = path.replace("\\", "/").casefold().removeprefix("_internal/")
    if relative.startswith("licenses/"):
        return "Licenses"
    if relative.startswith(("pyqt6/", "pyside6/", "shiboken6/")):
        return "Qt and bindings"
    if relative.startswith(("numpy/", "numpy.libs/")):
        return "NumPy and bundled BLAS"
    if relative.startswith("models/deepfilternet3_ll_onnx"):
        return "DeepFilter LL model"
    if relative.startswith("models/deepfilternet3_onnx"):
        return "DeepFilter Standard model"
    if relative == "models/silero_vad.onnx":
        return "Silero model"
    if relative in ("df.dll", "libdf.so"):
        return "DeepFilter runtime"
    if (relative.startswith("onnxruntime") and relative.endswith(".dll")) or relative.startswith(
        "libonnxruntime.so"
    ):
        return "ONNX Runtime"
    if relative in ("audioforge.exe", "audioforge") or relative.startswith("mic_eq/mic_eq_core"):
        return "Application executable and native core"
    return "Python and other runtime files"


def compare_bundle_sizes(current: dict[str, Any], previous: dict[str, Any]) -> str:
    """Summarize uncompressed payload changes using existing release manifests."""
    def sizes(manifest: dict[str, Any]) -> dict[str, int]:
        entries = manifest.get("files")
        if not isinstance(entries, list):
            raise ValueError("manifest files must be a list")
        result: dict[str, int] = {}
        seen: set[str] = set()
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError("manifest file must be an object")
            path, size = entry.get("path"), entry.get("size")
            if not isinstance(path, str) or not path or type(size) is not int or size < 0:
                raise ValueError("manifest file requires a path and nonnegative integer size")
            if path.casefold() in seen:
                raise ValueError(f"duplicate manifest path: {path}")
            seen.add(path.casefold())
            result[path] = size
        return result

    before, after = sizes(previous), sizes(current)
    old_total, new_total = sum(before.values()), sum(after.values())
    components: dict[str, list[int]] = {}
    for index, entries in enumerate((before, after)):
        for path, size in entries.items():
            components.setdefault(_bundle_component(path), [0, 0])[index] += size
    changes = sorted(
        ((path, after.get(path, 0) - before.get(path, 0)) for path in before.keys() | after.keys()),
        key=lambda change: (-abs(change[1]), change[0]),
    )
    lines = [
        "## Bundle size comparison",
        "",
        f"Uncompressed payload: {old_total:,} -> {new_total:,} bytes ({new_total - old_total:+,}).",
        "Compressed download sizes are separate from these payload sizes.",
        "Compressed component sizes are not additive in a solid archive.",
        "",
        "| Component | Previous bytes | Current bytes | Change |",
        "| --- | ---: | ---: | ---: |",
    ]
    for component, (old_size, new_size) in sorted(
        components.items(), key=lambda item: (-item[1][1], item[0])
    ):
        lines.append(f"| {component} | {old_size} | {new_size} | {new_size - old_size:+} |")
    lines.extend([
        "",
        "| Largest file changes (up to 20) | Previous bytes | Current bytes | Change |",
        "| --- | ---: | ---: | ---: |",
    ])
    for path, delta in [change for change in changes if change[1]][:20]:
        label = path.translate(_TABLE_CELL_ESCAPES)
        lines.append(f"| `{label}` | {before.get(path, 0):,} | {after.get(path, 0):,} | {delta:+,} |")
    if not any(delta for _, delta in changes):
        lines.append("| No payload size changes | | | |")
    return "\n".join(lines) + "\n"


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"{path} is invalid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _deepfilter_recipe_sha256(path: Path) -> str:
    """Hash recipe text canonically while preserving binary model hashes."""
    if path.suffix.casefold() not in DEEPFILTER_TEXT_RECIPE_SUFFIXES:
        return sha256_file(path)
    canonical = path.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n")
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _deepfilter_attestation_contract_errors(
    attestation: dict[str, Any],
    provenance: dict[str, Any],
    *,
    label: str = "DeepFilter attestation",
    target: str | None = None,
) -> list[str]:
    """Validate the shared DeepFilter attestation schema and build contract.

    ``target`` replaces the provenance target for a library built for another platform.
    """
    errors: list[str] = []
    if attestation.get("schema_version") != 1:
        errors.append(f"{label} schema_version must be 1")
    if attestation.get("kind") != "audioforge.deepfilter.build":
        errors.append(f"{label} kind is invalid")

    source = attestation.get("source")
    expected_upstream = provenance.get("upstream")
    if not isinstance(source, dict) or not isinstance(expected_upstream, dict):
        errors.append(f"{label} source/provenance upstream data is incomplete")
    else:
        for field in ("repository", "commit"):
            if source.get(field) != expected_upstream.get(field):
                errors.append(f"{label} source {field} does not match provenance")

    recipe = attestation.get("recipe")
    expected_build = provenance.get("build")
    if not isinstance(expected_build, dict) or not isinstance(recipe, dict):
        errors.append(f"{label} build identity is incomplete")
        return errors

    expected_fields = {**expected_build, "target": target or expected_build.get("target")}
    for field in ("target", "profile", "features", "default_features"):
        if recipe.get(field) != expected_fields.get(field):
            errors.append(f"{label} {field} does not match provenance")
    abi = attestation.get("abi")
    expected_exports = expected_build.get("required_exports")
    actual_exports = abi.get("required_exports") if isinstance(abi, dict) else None
    if not isinstance(expected_exports, list) or actual_exports != expected_exports:
        errors.append(f"{label} ABI exports do not match provenance")

    expected_patch = provenance.get("tract_linalg_patch")
    if not isinstance(expected_patch, dict):
        errors.append(f"{label} tract-linalg patch identity is missing from provenance")
    else:
        patch_bindings = {
            "tract_linalg_archive_sha256": "archive_sha256",
            "tract_linalg_patched_manifest_sha256": "patched_cargo_toml_sha256",
            "tract_linalg_build_rs_sha256": "build_rs_sha256",
        }
        for attested_name, provenance_name in patch_bindings.items():
            if recipe.get(attested_name) != expected_patch.get(provenance_name):
                errors.append(f"{label} {attested_name} does not match provenance")

    toolchain = attestation.get("toolchain")
    tested_rust = expected_build.get("tested_rust")
    if not isinstance(toolchain, dict) or not isinstance(toolchain.get("rustc"), str):
        errors.append(f"{label} Rust toolchain is missing")
    elif isinstance(tested_rust, str):
        tested_release = tested_rust.split(maxsplit=1)[0]
        if not toolchain["rustc"].startswith(f"rustc {tested_release} "):
            errors.append(f"{label} Rust toolchain does not match provenance")
    return errors


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    sizes = subparsers.add_parser("compare-sizes", help="compare existing bundle manifests")
    sizes.add_argument("--manifest", type=Path, required=True)
    sizes.add_argument("--previous-manifest", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "compare-sizes":
        print(
            compare_bundle_sizes(_load_json(args.manifest), _load_json(args.previous_manifest)),
            end="",
        )
        return 0
    return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Release provenance failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
