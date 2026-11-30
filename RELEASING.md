# Releasing AudioForge

A release is built once by the `Release package` workflow, then promoted
without rebuilding. The public release has exactly seven files: the portable
Windows archive, the per-user MSI, the corresponding-source archive, the Linux
tarball and AppImage, an evidence archive, and one `SHA256SUMS.txt`.

`package-linux` builds the Linux files on Ubuntu 24.04, the oldest supported
Linux release, from the same commit. The tarball and the AppImage each get a
checksum, a manifest and a metadata file that name this run and commit, and
`libdf.so` gets its build attestation. Promotion takes all of them from the
same candidate run as the approved Windows archive and checks them on Linux
(step 6).

## Version numbers

- **Major** (2.0.0): an update drops settings, presets or a supported system, or
  needs the user to do something first.
- **Minor** (1.25.0): features, or a change in how the app sounds by default.
- **Patch** (1.24.1): fixes only.

## Automated workflow

1. **Prepare one release commit.** Update the version, `CHANGELOG.md`, the
   upcoming `release-notes/release-notes-v<version>.md`, and documentation.
   Run `python/tools/check_versions.py`. Published notes live on
   [GitHub Releases](https://github.com/FueledByRedBull/audio-forge/releases)
   and in their tagged source, so only the upcoming notes stay in
   `release-notes/`; `check_versions.py` fails if any other file is there.
   Don't write archive sizes, hashes, or file counts into
   docs; the generated checksum and metadata sidecars own them.
2. **Build a candidate.** Dispatch `Release package` on the branch with
   `release_tag` blank. It hydrates and verifies the runtime assets and
   corresponding source, builds the portable app and MSI, and validates the
   exact archive. The jobs split the work:
   - `static` (version and evaluation hygiene checks, Ruff, Pyright, workflow
     check, source smoke, Semgrep, dependency and RustSec audits,
     `cargo fmt`) needs no built file and runs beside the packaging job.
   - `package-windows` hydrates and verifies the corresponding source first, so a
     source failure stops the run early, then builds DeepFilter from the pinned
     source in every run, builds the app, and uploads the candidate.
   - When it finishes, the pytest shards (`.github/pytest-shards.json`),
     the Rust tests with Clippy, and the release-mode stress test run on the
     files it produced: the packaged native module, `df.dll`, the models, and
     the CPU ONNX Runtime pass between jobs as a same-run artifact, never the
     Actions cache. Each job verifies them before testing, and checks the
     module's SHA-256.
   - `validate-candidate` runs beside those jobs, extracts the archive, and
     checks that its native module has the same SHA-256 the tests ran on.
   - `package-linux` runs beside `package-windows`. It binds an existing tag to
     its checkout, hydrates the same corresponding source, builds `libdf.so`
     and the bundle, packs the tarball and the AppImage, smoke-tests both, and
     stages the release files outside the working tree (provenance refuses a
     tree with untracked files). It then passes the packaged native module,
     `libdf.so`, the models and the CPU ONNX Runtime to the Linux test jobs as
     the `audioforge-release-linux-runtime` artifact.
   - `linux-tests` and `linux-pytest` run on those files once `package-linux`
     has finished. `linux-tests` runs Clippy and the Rust tests with `libdf.so`
     and the models, and a skipped DeepFilter or Silero test fails it. It also
     audits the runtime lock on Linux, because the Windows `static` job skips
     the lock's Linux-only entries. `linux-pytest` runs the same shards as
     `pytest`. Promotion refuses a candidate run in which any job of
     `Release package` is missing, skipped or did not succeed. It checks the
     Windows jobs (`static`, `package-windows`, each `pytest` shard,
     `rust-tests`, `rust-stress`, `validate-candidate`) and the Linux jobs
     (`package-linux`, `linux-tests`, each `linux-pytest` shard) by name.
   - The Linux bundle's paths are gated by
     `evaluation/release-bundle-path-baseline-linux.json`. Until that file
     exists, `package-linux` uploads this build's list as the
     `audioforge-linux-bundle-paths` artifact and stops before staging. Review
     the list (no FFmpeg, no GPL libraries, only the host libraries named in
     `linux_package.py`), commit it as that file, and dispatch again.

   Every job must pass: promotion refuses a run that is not successful. Fix
   failures on the branch without tagging or changing the version, and
   dispatch again. A new dispatch for the same `release_tag`, or for the same
   commit when it is blank, cancels a candidate still running
   (`cancel-in-progress: true`), so let a run you want to keep finish first. Promotion also binds the run attempt, so re-running only failed jobs
   doesn't produce a promotable candidate. Set `asset_source_tag`
   only to override where model assets come from (see
   [Runtime assets](#runtime-assets)). Supply an existing tag in
   `release_tag` only when rebuilding that tag.
3. **Record the candidate:** workflow run ID, source commit, and archive
   SHA-256. The candidate artifact expires after three days; an expired
   candidate must be rebuilt and revalidated.
4. **Tag the candidate commit** with an annotated `v<version>` tag; promotion
   refuses a lightweight one. A tag push doesn't rebuild anything. Never move a
   released tag to fix documentation; reconcile documentation in a later commit.
5. **Review hardware evidence (optional).** Hardware qualification workflows
   can add measurements when a suitable runner exists; they don't block
   publication, unlike the required
   [manual release checks](#manual-release-checks). `self_test.py` and `health_check.py` are the hardware checks
   that `release-hardware-qualify.yml` runs through
   `evaluate_hardware_validation.py`. They need a real audio route, so no
   hosted job can run them. `release-hardware-qualify-linux.yml` qualifies the
   Linux tarball the same way on a self-hosted Ubuntu 24.04 runner labelled
   `[self-hosted, linux, x64, audioforge-hardware]`, in a logged-in PipeWire
   session. Both hardware runners need Actions runner 2.336.0 or newer, which
   the dispatch check's `$/` reference requires. Its `sleep_resume` case reads systemd-sleep's journal entries, so
   the runner's user must be able to read the system journal (on Ubuntu, the
   `systemd-journal` group). Pass the tarball's SHA-256 as
   `expected_archive_sha256`. A matrix covers one artifact, so assemble the
   Windows and Linux cases in separate `release-hardware-matrix.yml` runs. Keep each measurement bound to its candidate
   revision and digest, never attribute an earlier candidate's results to the
   final binary, and name untested configurations in the release notes.
   The runner is a personal machine that executes repository code: register it
   only while a run is needed, and only for this repository. Like promotion,
   the hardware workflows are limited to `master` and to admin or maintain
   users, as described under step 6.
6. **Promote.** Run `Promote release candidate` with `release_tag`,
   `candidate_run_id`, and `expected_archive_sha256`. It downloads the same
   candidate bytes, verifies sidecars, evidence, and corresponding source
   against that digest, assembles a draft, and publishes only when all seven
   files are present and verified. Release notes come from the workflow
   revision; the binary stays bound to the tag. Reruns compare GitHub's
   SHA-256 digests in preflight, and the final check downloads and hashes
   every published file. Just before it creates or edits the release,
   `publish-release` re-reads the annotated tag from origin and fails unless it
   still points at the commit the verification jobs approved, so a tag moved
   while the `release` environment waited publishes nothing. Only a draft can
   be completed: a published release must already hold all seven files, and
   promotion uploads nothing into it.

   `verify-linux-candidate` checks the Linux files on Linux. It re-hashes the
   tarball and the AppImage against the digests `verify-candidate` staged, then
   extracts both and verifies each against its manifest and metadata sidecars,
   the reviewed Linux path baseline, its `libdf.so` attestation, the tag commit
   and the candidate run, and its bundled source status. The two manifests must
   list the same files, so the AppImage holds the tarball's bundle. Only then
   does it smoke-test both. `publish-release` waits for it too.

   Promotion's other two jobs share the work. `verify-candidate` installs the pinned pip packages
   and runs the candidate (the MSI and the executable) with a read-only token
   and no credentials in its checkout. Before it runs the MSI or the
   executable it locates the seven release files, stages them, records their
   SHA-256 and uploads the staged copies as an artifact. Only `publish-release`
   can write; it runs none of the candidate's code, re-hashes the staged files
   against the recorded digests and `expected_archive_sha256`, and publishes.
   The artifact is kept seven days so an environment approval can wait; after
   that the publish job fails and the candidate is promoted again.

   What restricts who can dispatch these workflows, and where:

   - **In the workflow files, a guard against mistakes.** Every job in
     `Promote release candidate` and in the hardware workflows starts by
     running the shared `.github/actions/authorize-dispatch` action (`uses:
     $/...`, which needs runner 2.336.0 or newer and resolves at the running
     commit with no checkout), which fails unless the run
     is on `refs/heads/master` and `github.triggering_actor` has the admin or
     maintain role (`GET /repos/{repo}/collaborators/{user}/permission`). They accept
     only `workflow_dispatch`; `check_workflows.py` rejects any other trigger.
     A copy of a file on another branch can delete this step or edit the
     action, so it does not bind that copy.
   - **In repository settings, which binds a branch copy.** `publish-release`,
     `qualify-hardware` and `assemble` declare `environment: release`, and
     that environment limits deployment branches to `master`, so GitHub
     refuses to start those jobs from any other ref even when the copy dropped
     the authorization step. A copy that also drops the `environment:` line is bound
     by neither; only the rules on who can push branches limit that.
     `verify-candidate` declares no environment because its token is
     read-only. If the environment is ever deleted, GitHub recreates it
     without branch rules on the next run, so recreate it with the master-only
     policy (Settings, Environments) before dispatching. Add required
     reviewers there if a second approval is wanted.
   - **In the token scope.** Only `publish-release` has `contents: write`;
     every other job in these workflows is read-only.

7. **Update the AUR package.** For a final release, download the published
   `AudioForge-v<version>-SHA256SUMS.txt`, then write the new `PKGBUILD` and
   `.SRCINFO` into a checkout of the `audioforge-bin` AUR repository, commit
   and push:

   ```sh
   python python/tools/aur_package.py --tag v<version> \
     --checksums AudioForge-v<version>-SHA256SUMS.txt --output ~/aur/audioforge-bin
   ```

   Pass `--pkgrel 2` (and so on) to republish the same version with packaging
   fixes. Release candidates are not published to the AUR.

GitHub release immutability is enabled: publication locks the assets and tag
and creates GitHub's
[release attestation](https://docs.github.com/en/code-security/how-tos/secure-your-supply-chain/secure-your-dependencies/verify-release-integrity).
Verify every asset on the draft before publishing. A self-hosted runner isn't
required.

## Versioning

Final tags are `vMAJOR.MINOR.PATCH`; release candidates are
`vMAJOR.MINOR.PATCH-rc.N`. The source version may use PEP 440 (`1.12.0rc1`);
`python/tools/release_version.py` maps it to Cargo's `1.12.0-rc.1`, the tag,
and the artifact name. MSI has only three numeric fields, so each 100-value
patch block reserves its last value for the final release: `1.12.0rc1` is MSI
`1.12.1` and final `1.12.0` is MSI `1.12.99`. RC numbers run 1–98 and patch
components up to 654. The MSI number is an installer identity only; the app
and release metadata keep the public version. RC promotion creates or verifies
a GitHub prerelease; final promotion rejects one.

## Runtime assets

Runtime binaries and models are never committed. `release-assets.json` owns
their paths, sizes, hashes, origins, and licenses, and
`python/tools/fetch_release_assets.py` hydrates them:

- `df.dll` is built from the pinned DeepFilter recipe
  (`build-support/deepfilter/`, `build_deepfilter.ps1`). The recipe is not an
  attestation; keep the per-build `target/deepfilter/df.dll.provenance.json`
  with its DLL. Matching source and settings don't promise byte-identical
  output across machines. The release workflow and Package check build it in
  every run; no cache supplies the DLL or its attestation. Only the Rust job of
  `ci.yml` restores them, keyed on the recipe files, and still runs
  `verify_release_assets.py` on what it restored.
- CPU-only ONNX Runtime and Silero v6.2.1 come from their recorded upstream
  identities.
- Both DeepFilter model archives come from the standing asset-source release:
  the workflow's `asset_source_tag` input, else the repository
  `AUDIOFORGE_ASSET_SOURCE_TAG` variable, else `fallback_release_tag` in
  `release-assets.json`. The fallback can supply raw assets or extract the
  exact models from an existing portable archive.

Every downloaded or extracted asset is verified against `release-assets.json`,
and so is each file already in place: one that fails is fetched again, not
kept. A source-built `df.dll` or `libdf.so` is checked against the attestation
beside it in `target/`, so a local attestation is a local trust root; the
release workflows build the library and verify it in one job.
Leave `fallback_release_tag` unchanged while the dependency assets are
unchanged; advance it only for a verified new asset source.

## Local build

From a clean clone with the hashed development environment:

```powershell
.\.venv\Scripts\python.exe python/tools/fetch_release_assets.py
.\.venv\Scripts\python.exe -m maturin develop --release --locked
.\.venv\Scripts\python.exe python\tools\verify_release_assets.py
```

Stale files under `dist/` are never valid packaging inputs. For a release
candidate, hydrate the corresponding source for the exact commit first (see
[licenses/SOURCE_DISTRIBUTION.md](licenses/SOURCE_DISTRIBUTION.md)):

```powershell
$env:AUDIOFORGE_SOURCE_DIR = "build/source-distribution"
$env:AUDIOFORGE_SOURCE_REVISION = (git rev-parse HEAD).Trim()
.\.venv\Scripts\python.exe python\tools\source_distribution.py bundle `
  --manifest licenses/source-manifest.json `
  --output $env:AUDIOFORGE_SOURCE_DIR `
  --revision $env:AUDIOFORGE_SOURCE_REVISION `
  --include-runtime-assets
```

Then build the portable tree from `AudioForge.spec` and the MSI from it:

```powershell
powershell -ExecutionPolicy Bypass -File .\build_exe.ps1
powershell -ExecutionPolicy Bypass -File .\build_msi.ps1 -AcceptWixEula
```

`build_msi.ps1` accepts the WiX Toolset 7 OSMF EULA only when you pass
`-AcceptWixEula`; without it the script stops before building. Review the
EULA before passing the switch. The release workflow passes it.

The MSI keeps the compression set in `installer/AudioForge.wxs`. The throwaway
`0.0.0` baseline that the upgrade test installs is built with
`-CompressionLevel none`, since nobody ships or downloads it.

`build_exe.ps1` verifies runtime assets, rebuilds the native extension with
locked Cargo resolution, collects dependency notices, and reuses PyInstaller's
analysis cache (`-Clean` forces a cold PyInstaller build). It fails before
PyInstaller on a missing or mismatched asset or a failed native rebuild.
Builds without models aren't a supported edition. The MSI payload must match
the portable tree; `python/tools/msi_smoke.py` checks extraction and per-user
install and uninstall. Archive creation and provenance commands belong to the
workflow; its solid LZMA2 settings come from
`evaluation/archive-format-benchmark.json`. The corresponding-source archive
holds upstream archives that are already compressed, so it uses a lighter level
(`-mx=5`).

## Release checks

Run the [development checks](CONTRIBUTING.md), including the release-mode
stress test, then:

```powershell
.\.venv\Scripts\python.exe -m pip_audit --require-hashes -r requirements/runtime.txt --disable-pip
.\.venv\Scripts\python.exe -m pip_audit --require-hashes -r requirements/dev.txt --disable-pip --ignore-vuln CVE-2026-59951 --ignore-vuln CVE-2026-114603 --ignore-vuln CVE-2026-126360 --ignore-vuln CVE-2026-116684 --ignore-vuln CVE-2026-116685 --ignore-vuln CVE-2026-116686 --ignore-vuln CVE-2026-115563 --ignore-vuln CVE-2026-132276
.\.venv\Scripts\python.exe python\tools\run_semgrep.py --sarif semgrep-results.sarif
.\.venv\Scripts\python.exe python\tools\check_versions.py
.\.venv\Scripts\python.exe python\tools\check_workflows.py
.\.venv\Scripts\python.exe python\tools\package_smoke.py --source-only
cargo audit
.\.venv\Scripts\python.exe python\tools\package_smoke.py
```

- **Semgrep:** `run_semgrep.py` fails on any ERROR or WARNING that isn't
  suppressed in source with `nosemgrep` and a reason. Review the notes by
  hand in the SARIF. `semgrep-rulesets.txt` lists registry packs, which can't
  be pinned, so a new registry rule can fail CI without a code change: fix the
  code or suppress the finding with its reason. It also lists three
  third-party collections (Trail of Bits, elttam, Apiiro). Semgrep loads no
  rules from a repository URL, so `run_semgrep.py` clones each one at its
  pinned commit into `build/semgrep-rules`; move a pin only after reading the
  rule changes between the two commits, and triage what the new commit finds.
- **RustSec:** `cargo audit` must be clean for the application lockfile; never
  add an ignore just to release. The separate
  `build-support/deepfilter/Cargo.lock` graph ignores only three reviewed
  unmaintained-crate notices (`RUSTSEC-2024-0436`, `RUSTSEC-2024-0370`,
  `RUSTSEC-2026-0319`); vulnerabilities there still block. CI runs the same
  audit, so a new notice shows up on a pull request, not at release time.
- **Python:** install `requirements/dev.txt` with `--require-hashes`; never
  release from an environment resolved from open `pyproject.toml` ranges.
  The runtime audit has no ignores. The development audit ignores only
  ids caused by a Semgrep pin. CVE-2026-59951, CVE-2026-116684,
  CVE-2026-116685, CVE-2026-116686 and CVE-2026-115563: Semgrep pins
  `mcp==1.29.0` and only its MCP server uses it. CVE-2026-114603 and
  CVE-2026-126360: Semgrep pins `opentelemetry-api~=1.37.0`; both are in
  parsing `tracestate` and `traceparent` values. Semgrep only exports
  telemetry and reads `traceparent` only from its own environment with tracing
  on, which `run_semgrep.py` never enables. CVE-2026-132276: Semgrep pins
  `wcmatch~=8.3`; the backtracking needs an attacker-controlled file name, and
  Semgrep matches only this repository's own paths. Remove each ignore when
  Semgrep allows `mcp>=1.30.0`, `opentelemetry-api>=1.45.2` or
  `wcmatch>=11.2`; `check_workflows.py` rejects an ignore once the lock stops
  pinning 1.29.0, 1.37.0 or 8.5.2.
- **Package check:** `package-check.yml` builds the bundle and the MSI and
  runs the package smoke, the hidden `--smoke-test` and the MSI smoke on every
  push to `master` and on pull requests that touch packaging inputs. It
  publishes nothing and is not a required check, because a path-filtered
  workflow does not report on other pull requests.
- **Workflow lint:** the `static` job of `ci.yml` runs `zizmor` over
  `.github/workflows`. Its version is locked in `requirements/dev.txt`. Fix a
  finding, or suppress it in the workflow with `# zizmor: ignore[<rule>]` and
  the reason on the same line. Run text interpolates no expressions:
  `release-package.yml` hands step and job outputs to its scripts as `AF_*`
  variables, and `check_workflows.py` requires each one to be exactly one such
  output.
- **Weekly checks:** `weekly-checks.yml` runs on Mondays from `master` and on
  demand. It downloads every pinned source archive again with no Actions cache,
  rebuilds the runtime assets from their pinned sources, and runs the Python and
  RustSec audits (only the pinned `cargo-audit` binary comes from a cache; the
  advisory database is fetched fresh). It holds a read-only token and publishes nothing. A failure
  means an upstream file or advisory changed since the last run; look at it
  before the next release.
- **Dependabot:** GitHub Actions version updates stay on, weekly and grouped
  into one pull request, to keep the pinned actions current. Python and Cargo
  version updates are off (`open-pull-requests-limit: 0`); security updates stay
  on. Scope each dependency refresh on its own and pass the build and package
  gates.

## Manual release checks

These checks run the packaged app on a real microphone, which no automated gate
does. They are required before tagging (step 4); a failure means fixing the
cause and building a new candidate. The hardware-qualification workflows in
step 5 stay optional and don't replace them. Run them on the candidate from
step 2 (the extracted portable archive, plus the MSI for item 13), not on source
or an earlier candidate. The criteria are fixed before the run. Keep the record
(candidate run ID and archive digest, date, machine, route, readings, what
wasn't covered) with the other unpublished evidence, as in step 5.

### 60-minute soak

The soak shows that a started AudioForge keeps memory, threads and handles flat
and neither drops audio nor restarts or recovers a stream for an hour. Its
criteria come from a one-hour pilot on 2026-10-15; the first unmuted runs, on
1.21.0 to CABLE Input and to Realtek Digital Output, logged no dropouts after
priming.

1. From PowerShell in the extracted folder, with sleep and screen lock off,
   start the app with factory settings in a scratch `APPDATA` that skips the
   first-run Guided Setup dialog:

   ```powershell
   $dir = "$env:USERPROFILE\soak"          # outside the repository
   $env:APPDATA = "$dir\appdata"
   New-Item -ItemType Directory -Force "$env:APPDATA\AudioForge" | Out-Null
   '{"schema_version": 2, "first_run_setup_state": "completed"}' |
     Set-Content "$env:APPDATA\AudioForge\config.json"
   Start-Process .\AudioForge.exe
   ```

2. Choose the real microphone as input and an output endpoint nobody listens
   to (**CABLE Input** when the release changes the output path, since only
   VB-Audio endpoints use the shorter period). Leave the toolbar **Mute**
   button off: a muted output empties the queue without counting underruns or
   callback sizes, so a muted run never tests the output queue. Make sure
   nothing records or plays that endpoint. Change nothing else, and don't
   press **Reset drop counter**. Stay off the Equalizer page, whose input
   analyser runs only while it shows. Press **Start** (minute 0), then
   run this in a second PowerShell window:

   ```powershell
   $dir = "$env:USERPROFILE\soak"
   $p = Get-Process AudioForge | Sort-Object StartTime | Select-Object -Last 1
   "time,private_bytes,cpu_seconds,threads,handles" | Set-Content "$dir\soak.csv"
   1..60 | ForEach-Object {
     Start-Sleep 60; $p.Refresh()
     "{0:s},{1},{2},{3},{4}" -f (Get-Date), $p.PrivateMemorySize64,
       $p.TotalProcessorTime.TotalSeconds, $p.Threads.Count, $p.HandleCount |
       Add-Content "$dir\soak.csv"
   }
   ```

   Row 5 is the 5-minute baseline and row 60 the end.
3. At minute 5 and minute 60, note the Health chip in the sidebar footer (the
   Health indicator below) and export diagnostics
   (**Health > Technical details > Export diagnostics**) into the same folder.

It passes only if all of these hold:

- Private memory in row 60 is within 5 % of row 5.
- In the minute-60 export's `runtime` section, `output_underrun_total`,
  `input_dropped_samples`, `input_backlog_dropped_samples`,
  `output_short_write_dropped_samples`, `stream_restart_count`,
  `output_recovery_count` and `output_recovery_event_count` are 0.
- No engine fault: `input_callback_error_count`, `output_callback_error_count`,
  `rt_buffer_overflow_count`, `lock_contention_count` and
  `suppressor_non_finite_count` are 0, `noise_backend_failed` is false, and at
  both readings the Health indicator names no fault other than gate chatter
  (`gate_chatter_event_count` may be above 0) or an input-level warning that
  comes from the room and the microphone gain (**Input: PEAKS TOO HIGH (N dB)**
  or **Input: LOW (N dB)**). Those two are allowed only while every counter above is 0.
- Median CPU is under 15 seconds a minute (a quarter of one core), from the
  differences between consecutive `cpu_seconds` values.

Threads, handles, `jitter_dropped_samples`, `output_retime_adjustment_count`,
`output_low_period_frames`, `output_low_period_failure_code` and
`output_sustained_callback_frames` are recorded, not gated. Zero frames or a
nonzero failure code means the stream wasn't on the shorter period, so the run
didn't test it. A sustained callback size of 0 usually means the output was
muted or never primed. A steady climb in threads or handles is a finding to
explain before tagging. The jitter counter adds up the samples that output drift
retiming trims. A route whose input and output run on separate clocks retimes
all the time, and the Health page counts these samples neither as drops nor as
an engine fault. Not covered: other machines and microphone routes, non-factory
settings, an audible output, device changes, sleep or resume, other audio
applications.
The fault criterion can fail: it would have failed 1.16.0, whose Drops row
called gate chatter an engine fault (see CHANGELOG).

### Hands-on checklist

Run it on the same extracted candidate, with the real microphone and a silent
output endpoint, after `--smoke-test` passes (hidden, 60 second limit, exit code
0, as [CONTRIBUTING](CONTRIBUTING.md) requires):

```powershell
$p = Start-Process .\AudioForge.exe -ArgumentList '--smoke-test' -WindowStyle Hidden -PassThru
if ($p.WaitForExit(60000)) { $p.ExitCode } else { $p.Kill(); 'timed out' }
```

Use a fresh `APPDATA` with no config so item 1 happens. An item passes only if
every part of its criterion holds; record "not run" for any skipped.

1. **First launch.** Start with no saved settings. Pass: the window draws with
   no error screen and **Guided Setup** opens over it. Finish or close it; the
   window then responds and no stream is running.
2. **Pages.** Open **Overview**, **Equalizer**, **Health** and **Settings**
   from the sidebar (Health and Settings are in its footer). Pass: each shows
   all its controls, no dialog opens, processing is stopped, and the About
   version (**Settings > Help**) is the candidate's.
3. **Start and Stop.** Press **Start**, speak, press **Stop** and answer
   **Stop audio**, then Start again. Pass: the input meter follows your voice,
   the Overview reads "Live" with a disc mark, and the Health page's Drops row
   stays clear for 30 seconds after Start. Stop first asks "Stop Audio?"
   ("Callers will hear nothing until audio is started again."), and **Keep
   running** (or Esc) leaves the audio running. After Stop the window stays
   open, the meters fall to idle and the Overview reads "Ready when you are"
   with an open ring.
4. **Mute.** While running, turn the toolbar **Mute** button on, then off.
   Pass: the button stays pressed, the Overview reads "Muted · others hear
   silence" with a square mark, the sidebar's Overview row reads "Live ·
   muted", and the tray tooltip says "Running / Muted"; unmuting returns all
   of them. The tray's **Mute Output** item follows the same state. Repeat with
   **Ctrl+M** in the window.
5. **Edit, Undo and Redo.** Drag one EQ band on the Equalizer page, then change
   the gate threshold in the **Noise gate** inspector. Press the sidebar's
   **Undo** twice and **Redo** twice, then repeat with **Ctrl+Z** and
   **Ctrl+Shift+Z**. Pass: each press moves exactly one edit and both values
   return exactly. After item 9, the first **Ctrl+Z** undoes your last edit, not
   one you never made.
6. **Preset load.** While running, load a built-in preset from the sidebar's
   **Presets** menu, then press **Undo**. Pass: the settings change without
   stopping audio or flagging a dropout, the preset's name shows, and Undo
   restores the previous settings.
7. **Health indicator and status message.** While running, mute the microphone
   in Windows sound settings for ten seconds. Pass: the Health chip in the
   sidebar footer names the quiet input and Health gives advice for it;
   unmuting clears both. After **Stop**, the advice and tooltips are gone and
   the Overview reads "Ready when you are".
8. **Tray and quit.** In **Settings > Tray and background**, turn on
   close-to-tray, start processing and close the window. Pass: audio keeps
   running, the tray tooltip reads "AudioForge: Running", **Show AudioForge**
   restores the same window, and a second launch shows that window instead of
   starting another stream. **Ctrl+Q** and the tray **Quit AudioForge** each
   quit without a prompt and leave no `AudioForge.exe` in Task Manager within
   five seconds. Relaunch, turn close-to-tray off, start processing and close
   the window. Pass: **Stop Audio and Quit?** appears with **Quit**, **Keep Running
   in Tray** (only while the tray icon shows) and **Cancel**. **Cancel** keeps
   audio running; **Quit** leaves no `AudioForge.exe` within five seconds. With
   unsaved changes, this question comes first, then Save, Discard or Cancel.
9. **Device change.** The device pickers and **Refresh** work only while
   stopped. Stop, pick another input in the toolbar and Start. Then, while
   running, disable that input in Windows sound settings, then enable it
   again. Pass: the meter follows the new input; when the device disappears
   the app stays responsive, the Overview reads "Your callers can't hear you"
   and offers **Choose another microphone**, and AudioForge picks no other
   device on its own; once the device is back the meter follows it again, by
   itself or after **Restart audio**. Stop and press **Refresh**: the device is
   listed and Start works.
10. **Guided Setup.** Open **Run Guided Setup** (**Settings > Options**), go to
    the first step that lists devices, and close it; open it again and close it
    during a level check. Pass: it closes cleanly both times, no stream is left
    running, and the settings are as before.
11. **Export diagnostics.** In **Health > Technical details**, press **Export
    diagnostics**. Pass: a file is written, shows the candidate's version and
    the soak's counters, and contains no Windows user name, device identifier
    or audio.
12. **Minimum size.** Drag the window to its smallest size (900 by 640), open
    each page, load a preset with a long name, and toggle **Mute**. Pass: no
    control overlaps another, no text is cut off without a tooltip, and the
    Health chip and the status message at the foot of the page are both
    readable. At this width the toolbar drops the AudioForge name, the Mode
    caption, the meter readings and the latency caption by design.
13. **Login startup.** On the portable copy and on the MSI install (with the
    previous release installed first, for the upgrade step). Pass for each:
    - **Configure login shortcut for this copy** creates one **AudioForge
      Login** shortcut in the Startup folder, switching it off removes it, and
      nothing is created without the switch.
    - Disable the shortcut in Windows Settings, then upgrade: the app reports
      it as configured, and it is still disabled.
    - Sign in with the saved input unplugged and plug it in within 60 seconds:
      the app waits in the tray, starts with output mute as it was, and uses no
      other device. If it stays unplugged, audio stays stopped with the reason
      in the tray and the log. With no tray, the process logs the failure and
      exits with no dialog.
    - An ordinary uninstall removes the shortcut; an upgrade doesn't. A shortcut
      reassigned to a portable copy survives uninstalling the MSI.
14. **Bypass and Raw look.** Switch the processing mode to **Bypass**, then
    **Raw Monitor**, then back to **Normal**. Pass: Bypass and Raw Monitor show
    the alert look, Normal returns to the ordinary look, and audio keeps
    flowing through all three.
15. **DeepFilterNet latency labels.** While running with audio flowing, select
    **DeepFilterNet LL (Fast)**, then **DeepFilterNet (Best Quality)** in the
    **Noise suppression** inspector's Backend list. Pass: the toolbar latency
    (`≥ N ms` while no route is measured) rises by about 15 ms for
    DeepFilterNet LL and by about 35 ms for DeepFilterNet compared with the
    suppressor off, audio keeps flowing, and Health shows no DeepFilter error.
16. **Recovery during setup.** Open **Run Auto Voice Setup** on the Overview
    (or **Measure latency** in the sidebar) while running. Pass: Health's
    Recovery row reads "paused during setup" while the dialog is open and
    returns to normal after it closes.

The checklist can fail: item 3's Drops criterion fails 1.16.0, which counted
three or four dropouts on every Start, and item 5's last sentence fails a
build that records a phantom edit after a device change.

### What is automated

Source tests run offscreen with no real device, so they don't show that the
drawn window, the tray or Windows' Startup behavior work. They cover only the
logic behind items 4-8, 11 and 13 (`test_quick_undo.py`, `test_quick_shell.py`,
`test_runtime_health_ui.py`, `test_login_startup*.py`, `test_single_instance.py`,
`test_desktop_controls.py`, `test_diagnostics_export.py`).

- `--smoke-test` (packaged exe, no audio) checks the window becomes visible with
  processing stopped, the Qt Quick view loaded, and the shortcut round trip and
  Auto-EQ solvers run: part of item 2 only. `package_smoke.py` never launches
  the app.
- `health_check.py --duration 1800` is the engine-only counterpart of the soak:
  the same kinds of counters, `--bundle-root` to load an extracted bundle, a
  real route. It reads no memory, thread or handle figure and doesn't run the
  app. `self_test.py` (also `--bundle-root`) checks a probe through a route.
- Everything else is manual.

## Packaging invariants

- `AudioForge.spec` is the package definition. `package_smoke.py` checks the
  exact bundled DLLs, models, native extension, and license notices, rejects
  duplicate top-level native-extension payloads, and rejects a stale
  bundle-version manifest.
- `evaluation/release-bundle-path-baseline.json` gates reviewed bundle path
  additions and removals, and `evaluation/release-bundle-path-baseline-linux.json`
  does the same for the Linux bundle. Its binary hashes are provenance, not
  reproducible-build expectations.
- `linux_package.py` refuses a Linux bundle that carries FFmpeg libraries,
  lacks the libxcb libraries Qt's xcb plugin needs, copies a library from a
  build-host package that is not in its permissive list, or holds an ELF file
  whose RPATH or RUNPATH names a directory outside the bundle. The interpreter
  actions/setup-python installs names its own lib directory in libpython and
  lib-dynload, so `build_linux.sh` removes those search paths with `patchelf`
  (installed by `package-linux`) after PyInstaller.
- The AppImage runtime pinned in `package-linux` (URL and SHA-256) must have
  a matching `appimage-runtime-type2-runtime-<tag>` entry in
  `licenses/source-manifest.json`; `check_workflows.py` fails when it does not.
  Moving to another runtime release means pinning the sources of the new
  runtime and its libraries first (see `licenses/SOURCE_DISTRIBUTION.md`).
- `prune_bundle.py` keeps every dependency `.dist-info` directory, removes a
  duplicate native-extension payload only when the canonical
  `_internal/mic_eq/mic_eq_core*.pyd` exists, matches the Qt FFmpeg libraries
  by pattern (`avcodec-*.dll` and the rest, whatever their soname version),
  fails the build when the FFmpeg payload, `_internal/mic_eq` or that
  extension is absent, and removes app-local
  `ucrtbase.dll` and `api-ms-win-*.dll`: Windows 10 and 11 always use the
  [system UCRT](https://learn.microsoft.com/en-us/cpp/windows/universal-crt-deployment).
  Package smoke fails if they return.
- Keep the NumPy BLAS DLL (`libscipy_openblas64_*`, named for the upstream
  build), `opengl32sw.dll`, `Qt6OpenGL.dll` and `QtOpenGL.pyd` (Qt Quick links
  the first; libshiboken imports the second, and the frozen app does not start
  without it), all models, the CPU-only ONNX Runtime, and `df.dll`. SciPy is a
  development-only dependency: nothing under `python/mic_eq` imports it, and
  `_internal/scipy` and `_internal/scipy.libs` must not appear in the bundle.
  The prune step removes unused Qt SVG payloads and plugins. Package smoke
  fails if a SciPy import or any removed payload returns. The release profile
  strips native symbols without changing optimization.
- Bundled DeepFilter and Silero assets take precedence over the working
  directory and user paths. External DeepFilter paths require
  `AUDIOFORGE_ALLOW_EXTERNAL_DF=1`. Runtime-asset and bundle paths stay
  repository-relative without `..`.
- Release validation covers fixed-buffer overflow and drop diagnostics and
  model-discovery smoke checks.
- `licenses/source-manifest.json` is generated by
  `source_distribution.py manifest`; regenerate it when its inputs change and
  review the source closure instead of hand-editing entries.
- Original AudioForge source stays MIT; new candidate builds use PySide6 and
  dynamically replaceable LGPLv3 Qt libraries. Earlier PyQt6 packages retain
  their GPLv3 terms. Complete the corresponding-source and library-replacement
  arrangements and component review
  in [licenses/THIRD_PARTY_NOTICES.md](licenses/THIRD_PARTY_NOTICES.md) before
  publishing; a generated license inventory alone doesn't satisfy them.

## Login startup lifecycle

Login startup is off by default. The packaged app's **Settings > Tray and
background > Configure login shortcut for this copy** explicitly creates one per-user
`AudioForge Login.lnk` in the Windows Startup known folder. Its target is the
current executable, with a separate `--login-startup` argument and ownership
description. Configuration is represented by that shortcut, not another setting.
Source launches do not offer registration.

The page reports **configured**, not **enabled**: Windows Settings or Task Manager
can disable a Startup-folder app. AudioForge neither reads undocumented
`StartupApproved` values nor rewrites a configured shortcut on launch, repair, or
upgrade. Windows documents these controls in
[Configure startup applications](https://support.microsoft.com/en-gb/windows/experience/startup-boot/configure-startup-applications-in-windows).
Remove the shortcut explicitly before moving a portable copy, then configure it
from the new location. An unreadable, unrecognized, or other-copy shortcut is
preserved; remove that stale entry in the Startup folder before reassignment.

A login launch does not focus an existing session. A new session opens in the
tray and waits at most 60 seconds for that tray and the exact persisted input and
output endpoint IDs. It starts only after settings and any bound route preset
restore successfully, preserving output mute. Stop, route edits, or removing the
registration cancel pending startup. Missing devices never select replacements
automatically. Failure leaves audio stopped with tray/status/log evidence; if no
tray becomes available, the process logs the failure and exits without a dialog.

The MSI invokes the installed executable's `--remove-login-startup` helper before
`RemoveFiles` on ordinary uninstall, excluding major upgrade removal. It removes
only a link whose target, arguments, and description all match that executable.
The helper constructs no Qt application or audio processor. Unrecognized or
unreadable links remain; helper failure is recorded by MSI and does not prevent
uninstall. A failed uninstall can therefore leave the app installed with its
login shortcut already removed. Re-enabling remains an explicit user action.

Source tests cover shortcut ownership with fake COM and temporary folders, quiet
duplicate acquisition, endpoint retry/cancellation, and mute/preset guards. Before
shipping, verify the exact portable/MSI payload on Windows: explicit opt-in/out,
Windows-disabled registration surviving upgrade, delayed endpoint enumeration,
tray recovery/absence, ordinary uninstall cleanup, and preservation of a shortcut
reassigned to a portable copy. Source tests do not establish those installer or
Windows-shell lifecycle results; item 13 of the
[hands-on checklist](#hands-on-checklist) lists the checks.

## Local build cleanup

Check exact output paths before deleting. Completed `dist/` packages and Rust
build outputs are disposable only after required candidates and unpublished
evidence are kept elsewhere; prefer each tool's own clean command. Don't
delete `target/` or `build/` wholesale: they can hold the project Python, the
hydrated runtime DLLs, source receipts, and unpublished measurements. Keep
virtual environments and `models/`.
