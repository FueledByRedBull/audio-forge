# Releasing AudioForge

AudioForge releases come from one workflow, `.github/workflows/release.yml`. A manual
run on `master` builds five files: the Windows portable `.7z`, the Windows per-user
`.msi`, the Linux `.tar.gz`, `CORRESPONDING-SOURCE.json` and `SHA256SUMS.txt`. It
puts them in a draft GitHub Release. The owner tests the files in that draft, and
pushing the release tag publishes the same draft. A tag push never builds anything,
so the files people download are the files that were tested.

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
2. **Merge to `master` and wait for CI (`.github/workflows/ci.yml`) to pass there.**
   - `lint`: Ruff, Pyright, `pip-audit` (both `requirements/runtime.txt` and `requirements/dev.txt`),
     `cargo audit` (both `Cargo.lock` and `build-support/deepfilter/Cargo.lock`), `check_versions.py`,
     `cargo fmt --check`, `cargo clippy`, and `--no-default-features` / `--features vad` checks.
   - `rust-tests`: Rust unit and stress tests on Windows and Linux.
   - `python-tests`: Native extension build (`maturin develop --release --locked`) + full `pytest` suite on Windows and Linux.
3. **Build the draft.** Run **Actions → Release → Run workflow** on `master`.
   - `build-windows` hydrates runtime assets (including the DeepFilterNet source build),
     builds and packs `AudioForge-v<version>-win64-ultra.7z`, smoke-tests the extracted
     portable bundle (`package_smoke.py` + `AudioForge.exe --smoke-test`), builds
     `AudioForge-v<version>-win64.msi`, and runs `msi_smoke.py --install-uninstall --upgrade-from`.
   - `build-linux` hydrates runtime assets, builds `dist/AudioForge` (`./build_linux.sh`),
     packs `AudioForge-v<version>-linux-x86_64.tar.gz`, and extracts and smoke-tests
     the packaged binary (`AudioForge --smoke-test`).
   - `verify-release` checks that exactly the expected files were built and writes
     `CORRESPONDING-SOURCE.json`. The copyleft source archives it lists are hosted on
     this repository's `third-party-sources-2026-12` release; `verify-release`
     downloads each one and compares its SHA-256 with the pinned value. It then writes
     and checks `SHA256SUMS.txt` and uploads the five files as the
     `verified-release-bundle` artifact.
   - `create-draft` runs only on `master`. It refuses to continue unless CI passed on
     the commit, the version's tag does not exist yet and no published release has
     that version. It deletes an older draft for the same version, requires
     `release-notes/release-notes-v<version>.md`, creates one draft release from the
     five files with the run's commit as its target, and reads the draft back to
     check its files and target. The run summary shows the draft's link, its release
     id, the commit and the SHA-256 of each file. Keep those; step 6 compares them.

   A run from any other branch is a dry run: it stops after `verify-release` and
   makes no draft.
4. **Real-audio check (about 10 minutes, plus build time).** CI cannot hear audio,
   so this is the release's only test on a real mic, cable and headphones. Tag only
   after every Windows item passes; Linux may be recorded as not run.
   1. Signed in to GitHub in the browser, open the draft link from the run summary
      (drafts are visible only to people with write access) and download its files.
      Extract the Windows portable `.7z`. Steps 4.2-4.4 use that extracted build.
   2. **Counters (2 minutes, unattended).** Before opening AudioForge, run from the
      repository root, with device names exactly as Windows lists them:
      ```powershell
      .\.venv\Scripts\python.exe python/tools/health_check.py --duration 120 --noise-model deepfilter --bundle-root "<folder containing AudioForge.exe>" --input-device "<exact mic name>" --output-device "CABLE Input (VB-Audio Virtual Cable)"
      ```
      It must exit 0. It fails on dropped samples, underruns, stream restarts and a
      growing noise-suppressor backlog.
   3. **Route.** Open the extracted `AudioForge.exe`, send the mic to **CABLE Input**,
      and record **CABLE Output** in OBS with OBS audio monitoring off. Run
      **Auto Voice Setup → Keep & Finish**; speech must still reach OBS afterwards.
   4. **Five minutes with Listen to myself on** (headphones on a separate audio device
      if you have one), recording in OBS the whole time:
      - Say the same short phrase at the start, middle and end, softly and loudly.
        During loud speech the Limiter card's gain-reduction meter must move.
      - Toggle **Listen to myself** and move its volume: only the headphones change.
      - Mute, then unmute: both the headphones and OBS go silent and come back.
      - Pick **CABLE Input** as the headphones device: AudioForge refuses it and OBS
        keeps receiving speech.
      - Afterwards, replay the OBS recording and listen for clicks, gaps and missing
        syllables. The headphone delay must feel the same at the end as at the start,
        and **Health** must show no new drops, dropouts or restarts.
   5. **Linux.** When the changes since the last release touched
      `rust-core/src/audio/` or the PipeWire path and a Linux machine is available,
      repeat 4.3-4.4 with the `.tar.gz`: send to **AudioForge Mic Input**, record
      **AudioForge Mic** in OBS, and use **AudioForge Mic Input** for the refusal
      check. Otherwise write down "Linux: not run".
   6. Write one line: `Tested on: <OS>, <mic>, <headphones>, Release run <id>` (plus
      the Linux result) and add it to the draft's release text. Editing the text does
      not change the files. Do not commit it: a new commit would change the SHA you
      tested.
5. **If a check fails,** fix it on a branch, merge to `master`, wait for CI and run
   the workflow again (step 3). The new run deletes the old draft and makes a new
   one. No tag was pushed, so the version number is not spent. Do not run the
   workflow again after a passing test: the new draft would hold files nobody
   tested, and step 8 refuses to publish them.
6. **If every Windows check passes, check the draft before tagging.** Confirm, for
   the draft of `v<version>`:
   - its release id is the one in the summary of the run that was tested;
   - its `target_commitish` is that run's commit;
   - CI passed on that commit (a successful `ci.yml` push run on `master`);
   - its `SHA256SUMS.txt` matches the SHA-256 lines recorded in step 3.
   ```powershell
   gh api --paginate "repos/FueledByRedBull/audio-forge/releases?per_page=100" --jq '.[] | select(.draft) | {id, tag_name, target_commitish, assets: [.assets[] | {id, name}]}'
   gh run list --workflow ci.yml --event push --branch master --commit <tested-sha> --status success
   gh api -H "Accept: application/octet-stream" repos/FueledByRedBull/audio-forge/releases/assets/<SHA256SUMS.txt asset id>
   ```
7. **Create and push an annotated tag on exactly that commit**, then check the
   remote tag: its object type must be `tag`, and the tag object must point at the
   tested commit. The tag message carries the `SHA256SUMS-SHA256:` line from the
   summary of the tested run (the SHA-256 of that run's `SHA256SUMS.txt`), which
   ties the tag to the tested files.
   ```powershell
   git fetch origin
   git tag -a v<version> <tested-sha> -m "AudioForge v<version>" -m "SHA256SUMS-SHA256: <digest from the tested run's summary>"
   git cat-file -t v<version>   # must print "tag"
   git push origin v<version>
   gh api repos/FueledByRedBull/audio-forge/git/ref/tags/v<version> --jq .object
   gh api repos/FueledByRedBull/audio-forge/git/tags/<object sha from the line above> --jq .object
   ```
8. **The tag push publishes the draft.** The `publish-draft` job does not build. It
   stops without publishing unless, in this order: the tag is annotated, points
   at a commit and names a `SHA256SUMS.txt` digest in its message; no published
   release exists for the tag and exactly one draft does; the draft's target is
   that commit; CI passed on that commit; and the draft's files are exactly the
   five expected names, its `SHA256SUMS.txt` has the digest the tag names, and
   `sha256sum -c SHA256SUMS.txt` passes. It then publishes that draft by its
   release id. A final version becomes the latest release, which is what the
   app's update check reads. If the job fails on a network or API error, or was
   cancelled while it waited for another release run, re-run it from the Actions
   page; it does not rebuild.

A release tag is never moved or deleted (a ruleset on `v*` tags blocks both), and a
published release is locked: its tag and files cannot change. A mistake found after
the tag is pushed is fixed in the next version number.

### Release candidates

A release candidate follows the same steps. Set the version to `<version>rcN` in
`pyproject.toml` (the other files use their own spelling, which `check_versions.py`
checks), name the notes `release-notes/release-notes-v<version>-rc.N.md`, and tag
`v<version>-rc.N`. The draft is marked as a pre-release, and publishing keeps it a
pre-release that is never the latest release, so the app's update check does not
offer it.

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
