# Releasing AudioForge

AudioForge uses a single tag-triggered release workflow (`.github/workflows/release.yml`)
that builds the Windows portable `.7z`, Windows per-user `.msi`, Linux `.tar.gz`,
and `SHA256SUMS.txt`, then publishes them to GitHub Releases.

## Version numbers

- **Major** (`2.0.0`): drops settings, presets, or a supported OS, or needs manual user migration.
- **Minor** (`1.26.0`): new features or a change in default audio behavior.
- **Patch** (`1.25.1`): bug fixes only.

## Cutting a release

1. **Bump versions and notes in one commit.**
   - Update the version in `pyproject.toml`, `rust-core/Cargo.toml`, `Cargo.lock`,
     `python/mic_eq/__init__.py`, and
     `installer/linux/io.github.FueledByRedBull.AudioForge.metainfo.xml`
     (`installer/AudioForge.wxs` reads the version dynamically from `pyproject.toml` during
     `build_msi.ps1`). When preset fields or accepted ranges changed since the last release,
     also raise `PRESET_FORMAT_VERSION` in `python/mic_eq/config_parts/shared.py` to match
     the release version being prepared.
   - Add an entry to `CHANGELOG.md` and create `release-notes/release-notes-v<version>.md`
     (removing the previous release's notes file so only the upcoming notes remain).
   - Verify version parity:
     ```powershell
     .\.venv\Scripts\python.exe python/tools/check_versions.py
     ```
2. **Wait for CI (`.github/workflows/ci.yml`) to pass on `master`.**
   - `lint`: Ruff, Pyright, `pip-audit` (both `requirements/runtime.txt` and `requirements/dev.txt`),
     `cargo audit` (both `Cargo.lock` and `build-support/deepfilter/Cargo.lock`), `check_versions.py`,
     `cargo fmt --check`, `cargo clippy`, and `--no-default-features` / `--features vad` checks.
   - `rust-tests`: Rust unit and stress tests on Windows and Linux.
   - `python-tests`: Native extension build (`maturin develop --release --locked`) + full `pytest` suite on Windows and Linux.
3. **Tag and push.**
   ```powershell
   git tag -a v<version> -m "AudioForge v<version>"
   git push origin v<version>
   ```
   Pushing a `v*.*.*` tag triggers `.github/workflows/release.yml` automatically:
   - `build-windows` hydrates runtime assets (including the DeepFilterNet source build),
     builds and packs `dist/AudioForge-v<version>-win64-ultra.7z`, smoke-tests the extracted
     portable bundle (`package_smoke.py` + `AudioForge.exe --smoke-test`), builds
     `dist/AudioForge-v<version>-win64.msi`, and runs `msi_smoke.py --install-uninstall --upgrade-from`.
   - `build-linux` hydrates runtime assets, builds `dist/AudioForge` (`./build_linux.sh`),
     packs `dist/AudioForge-v<version>-linux-x86_64.tar.gz`, and extracts and smoke-tests
     the packaged binary (`AudioForge --smoke-test`).
   - `verify-release` runs on both tag pushes and `workflow_dispatch` dry-runs: it verifies
     the exact expected artifact set, generates and verifies `CORRESPONDING-SOURCE.json`
     (including pinned SHA-256 digests and live URL reachability), writes and verifies
     `SHA256SUMS.txt`, and uploads the `verified-release-bundle` artifact.
   - `publish` runs only on tag pushes (never `workflow_dispatch`), confirms CI passed on
     the tagged commit, re-verifies `SHA256SUMS.txt`, and creates the GitHub Release
     (`--verify-tag`) with `release-notes/release-notes-v<version>.md`.
   - You can dry-run the Windows build, Linux build, and `verify-release` without publishing
     via `workflow_dispatch`.

## Local packaging & smoke checks

```powershell
.\.venv\Scripts\python.exe python/tools/fetch_release_assets.py
.\build_exe.ps1 -PythonPath .\.venv\Scripts\python.exe -Clean
.\.venv\Scripts\python.exe python/tools/package_smoke.py --dist dist\AudioForge
.\dist\AudioForge\AudioForge.exe --smoke-test
.\build_msi.ps1 -PythonPath .\.venv\Scripts\python.exe -AcceptWixEula
```

## Runtime assets

Runtime assets (CPU ONNX Runtime, Silero VAD, and DeepFilterNet models) are pinned by
SHA-256 in `release-assets.json`. The fallback release is pinned once in `release-assets.json`,
and `python/tools/fetch_release_assets.py` reads that manifest by default:

```powershell
.\.venv\Scripts\python.exe python/tools/fetch_release_assets.py
.\.venv\Scripts\python.exe python/tools/verify_release_assets.py
```
