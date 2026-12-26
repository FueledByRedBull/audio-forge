"""Static contract checks for GitHub Actions CI and Release workflows."""

from __future__ import annotations

from pathlib import Path
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CI_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"
RELEASE_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "release.yml"


def _load_yaml(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_ci_workflow_enforces_master_isolation_audits_and_windows_fail_fast() -> None:
    ci = _load_yaml(CI_WORKFLOW)
    concurrency = ci["concurrency"]
    assert "github.sha" in concurrency["group"], "master commits must not share one pending concurrency slot"
    assert "refs/heads/master" in str(concurrency["cancel-in-progress"])

    lint_steps = ci["jobs"]["lint"]["steps"]
    lint_runs = "\n".join(step.get("run", "") for step in lint_steps)
    assert "--pythonplatform Windows" in lint_runs
    assert "pip_audit --require-hashes -r requirements/runtime.txt --disable-pip" in lint_runs
    assert "pip_audit --require-hashes -r requirements/dev.txt --disable-pip" in lint_runs
    assert "cargo audit --deny warnings" in lint_runs
    assert "build-support/deepfilter/Cargo.lock" not in lint_runs
    assert "--features deepfilter" in lint_runs
    audit_idx = next(i for i, s in enumerate(lint_steps) if s.get("name") == "RustSec audit")
    save_idx = next(
        i for i, s in enumerate(lint_steps) if s.get("name") == "Save pinned cargo-audit and advisory database"
    )
    assert save_idx > audit_idx, "cargo-audit cache must save after cargo audit populates advisory-db"

    for job_name, job in ci["jobs"].items():
        assert isinstance(job.get("timeout-minutes"), int), f"{job_name} must define timeout-minutes"
        for step in job["steps"]:
            if str(step.get("uses", "")).startswith("dtolnay/rust-toolchain@"):
                assert step.get("with", {}).get("components") == "rustfmt, clippy", (
                    f"{job_name} rust-toolchain must match rust-toolchain.toml components"
                )
            if step.get("shell") == "pwsh" and "run" in step:
                assert "$PSNativeCommandUseErrorActionPreference = $true" in step["run"], (
                    f"{job_name}/{step.get('name')} must fail fast on native Windows exits"
                )


def test_ci_test_jobs_hydrate_deepfilter_models_on_every_os() -> None:
    """Real-model DeepFilter tests must run in CI rather than skip on missing AFDF files."""
    ci = _load_yaml(CI_WORKFLOW)
    for job_name in ("rust-tests", "python-tests"):
        job = ci["jobs"][job_name]
        assert job["strategy"]["matrix"]["os"] == ["windows-2025", "ubuntu-24.04"]
        for os_name in ("Windows", "Linux"):
            hydrate_runs = [
                step["run"]
                for step in job["steps"]
                if f"runner.os == '{os_name}'" in str(step.get("if", ""))
                and "fetch_release_assets.py" in step.get("run", "")
            ]
            assert len(hydrate_runs) == 1, f"{job_name} must hydrate assets once on {os_name}"
            run = hydrate_runs[0]
            for flag in ("--only-cpu-runtime", "--only-silero-model", "--only-deepfilter-models"):
                assert f"fetch_release_assets.py {flag}" in run, f"{job_name}/{os_name} must run {flag}"
            if job_name == "python-tests":
                assert (
                    "fetch_release_assets.py --only-deepfilter-models --keep-deepfilter-sources" in run
                ), (
                    f"{job_name}/{os_name} must keep upstream DeepFilter archives for real-model "
                    "ONNX parity tests"
                )
            if os_name == "Windows":
                deepfilter_line = next(
                    line for line in run.splitlines() if "--only-deepfilter-models" in line
                )
                lines = [line.strip() for line in run.splitlines()]
                exit_check = lines[lines.index(deepfilter_line.strip()) + 1]
                assert exit_check == "if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }", (
                    f"{job_name}/{os_name} must fail fast when DeepFilter hydration fails"
                )


def test_release_workflow_smokes_extracted_archives_upgrades_and_exact_checksums() -> None:
    rel = _load_yaml(RELEASE_WORKFLOW)
    assert rel["jobs"]["build-windows"]["timeout-minutes"] >= 90
    assert rel["jobs"]["build-linux"]["timeout-minutes"] >= 90
    for job_name, job in rel["jobs"].items():
        assert isinstance(job.get("timeout-minutes"), int), f"{job_name} must define timeout-minutes"
        for step in job["steps"]:
            if str(step.get("uses", "")).startswith("dtolnay/rust-toolchain@"):
                assert step.get("with", {}).get("components") == "rustfmt, clippy", (
                    f"{job_name} rust-toolchain must match rust-toolchain.toml components"
                )
            if step.get("shell") == "pwsh" and "run" in step:
                assert "$PSNativeCommandUseErrorActionPreference = $true" in step["run"], (
                    f"{job_name}/{step.get('name')} must fail fast on native Windows exits"
                )

    win_runs = "\n".join(step.get("run", "") for step in rel["jobs"]["build-windows"]["steps"])
    assert "7z x -y" in win_runs, "Windows release must smoke-test the extracted portable archive"
    assert "--upgrade-from" in win_runs, "Windows MSI smoke must exercise in-place upgrade"

    linux_runs = "\n".join(step.get("run", "") for step in rel["jobs"]["build-linux"]["steps"])
    assert "-maxdepth 3" in linux_runs, "Linux tarball nests AudioForge executable at depth 3"
    assert '[ ! -x "$EXTRACTED" ]' in linux_runs

    verify_runs = "\n".join(step.get("run", "") for step in rel["jobs"]["verify-release"]["steps"])
    assert "--verify-source-urls" in verify_runs
    assert "--verify-source-hashes" in verify_runs, "hosted copyleft source archives must match their pins"
    assert "find . -mindepth 1" in verify_runs, "must reject unexpected nested files or directories"
    assert "sha256sum -c SHA256SUMS.txt" in verify_runs

    cleanup = _load_yaml(REPO_ROOT / ".github" / "workflows" / "cache-cleanup.yml")
    assert cleanup["jobs"]["cleanup"]["runs-on"] == "ubuntu-24.04"


RELEASE_FILE_NAMES = (
    "AudioForge-${TAG}-win64-ultra.7z",
    "AudioForge-${TAG}-win64.msi",
    "AudioForge-${TAG}-linux-x86_64.tar.gz",
    "CORRESPONDING-SOURCE.json",
    "SHA256SUMS.txt",
)


def _job_runs(job: dict) -> str:
    return "\n".join(step.get("run", "") for step in job["steps"])


def test_release_workflow_builds_only_on_dispatch_and_drafts_only_on_master() -> None:
    rel = _load_yaml(RELEASE_WORKFLOW)
    triggers = rel[True]  # PyYAML reads the bare `on:` key as boolean true.
    assert set(triggers) == {"push", "workflow_dispatch"}
    assert triggers["push"] == {"tags": ["v*.*.*"]}
    assert rel["permissions"] == {"contents": "read"}

    jobs = rel["jobs"]
    assert set(jobs) == {"build-windows", "build-linux", "verify-release", "create-draft", "publish-draft"}
    for job_name in ("build-windows", "build-linux", "verify-release"):
        assert jobs[job_name]["if"] == "github.event_name == 'workflow_dispatch'", (
            f"{job_name} must not run on tag pushes; the tag publishes the tested draft"
        )
        assert "permissions" not in jobs[job_name], f"{job_name} must keep the read-only workflow token"
    assert jobs["verify-release"]["needs"] == ["build-windows", "build-linux"]

    draft = jobs["create-draft"]
    assert draft["needs"] == ["verify-release"]
    assert draft["if"] == "github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/master'"
    assert draft["environment"] == "release"
    assert draft["permissions"] == {"actions": "read", "contents": "write"}
    assert draft["concurrency"] == {"group": "release-draft", "cancel-in-progress": False}

    draft_runs = _job_runs(draft)
    for name in RELEASE_FILE_NAMES:
        assert name in draft_runs
    assert "release-artifacts/*" not in draft_runs, "the draft must carry explicit verified release files"
    ordered_markers = (
        '--commit "$GITHUB_SHA"',
        "git/matching-refs/tags/",
        'NOTES="release-notes/release-notes-${TAG}.md"',
        "sha256sum -c SHA256SUMS.txt",
        # The older draft is deleted only once its replacement is complete.
        ".draft == true",
        "-X DELETE",
        'gh release create "$TAG"',
        ".target_commitish",
        "GITHUB_STEP_SUMMARY",
    )
    positions = [draft_runs.index(marker) for marker in ordered_markers]
    assert positions == sorted(positions), "create-draft checks must run in order"
    create_line = next(line for line in draft_runs.splitlines() if 'gh release create "$TAG"' in line)
    assert "--draft" in create_line
    assert '--target "$GITHUB_SHA"' in create_line
    assert '--notes-file "$NOTES"' in create_line
    assert "--verify-tag" not in create_line, "the tag must not exist while the draft is made"


def test_release_workflow_tag_push_publishes_the_tested_draft_only_after_every_check() -> None:
    rel = _load_yaml(RELEASE_WORKFLOW)
    publish = rel["jobs"]["publish-draft"]
    assert publish["if"] == "github.event_name == 'push' && startsWith(github.ref, 'refs/tags/v')"
    assert "needs" not in publish, "publishing must never wait on or use a fresh build"
    assert publish["permissions"] == {"actions": "read", "contents": "write"}
    assert publish["concurrency"] == {"group": "release-draft", "cancel-in-progress": False}
    for step in publish["steps"]:
        uses = str(step.get("uses", ""))
        assert not uses.startswith("actions/download-artifact@"), "publish-draft must use the draft's own files"
        assert not uses.startswith("actions/checkout@"), "publish-draft needs no source checkout"

    publish_runs = _job_runs(publish)
    for name in RELEASE_FILE_NAMES:
        assert name in publish_runs
    ordered_markers = (
        "git/ref/tags/",
        '"$REF_TYPE" != "tag"',
        "git/tags/",
        'echo "commit=$TARGET_SHA" >> "$GITHUB_OUTPUT"',
        "SHA256SUMS-SHA256: ",
        '"$DRAFT_COUNT" -ne 1',
        '"$DRAFT_TARGET" != "$TAG_COMMIT"',
        '--event push --branch master --commit "$TAG_COMMIT"',
        "Accept: application/octet-stream",
        # The draft must hold the SHA256SUMS.txt the tag message names: the tested files.
        '"$DRAFT_SUMS_SHA256" != "$TESTED_SUMS_SHA256"',
        "sha256sum -c SHA256SUMS.txt",
        "-X PATCH",
    )
    positions = [publish_runs.index(marker) for marker in ordered_markers]
    assert positions == sorted(positions), "publish-draft must finish every check before publishing"
    assert publish_runs.count("-X PATCH") == 2, "only the final step may publish"
    assert "-X PATCH" in publish["steps"][-1]["run"], "publishing must be the last step"
    assert "-F draft=false -F prerelease=true -f make_latest=false" in publish_runs
    assert "-F draft=false -F prerelease=false -f make_latest=true" in publish_runs
    assert "gh release create" not in publish_runs
    assert "-X DELETE" not in publish_runs


def test_release_workflow_has_no_generated_notes_and_no_expression_in_scripts() -> None:
    text = RELEASE_WORKFLOW.read_text(encoding="utf-8")
    assert "--generate-notes" not in text, "release notes must come from the checked-in notes file"
    rel = _load_yaml(RELEASE_WORKFLOW)
    for job_name, job in rel["jobs"].items():
        for step in job["steps"]:
            assert "${{" not in step.get("run", ""), f"{job_name}/{step.get('name')} must pass values through env"
            uses = str(step.get("uses", ""))
            if uses:
                ref = uses.split("@", 1)[1]
                assert len(ref) == 40 and all(c in "0123456789abcdef" for c in ref), (
                    f"{job_name} must pin {uses} to a full commit SHA"
                )
            if uses.startswith("actions/checkout@"):
                assert step["with"]["persist-credentials"] is False
            if "pip install" in step.get("run", ""):
                assert "--require-hashes" in step["run"]
            if "fetch_release_assets.py" in step.get("run", ""):
                env = {**(job.get("env") or {}), **(step.get("env") or {})}
                assert "GH_TOKEN" in env, (
                    f"{job_name}/{step.get('name')} runs fetch_release_assets.py without GH_TOKEN"
                )


def _assert_all_actions_pinned(workflow: dict, label: str) -> None:
    for job_name, job in workflow["jobs"].items():
        for step in job["steps"]:
            uses = str(step.get("uses", ""))
            if uses:
                ref = uses.split("@", 1)[1]
                assert len(ref) == 40 and all(c in "0123456789abcdef" for c in ref), (
                    f"{label}/{job_name} must pin {uses} to a full commit SHA"
                )


def test_ci_workflow_pins_actions_uses_rust_cache_and_isolates_asset_caches() -> None:
    ci = _load_yaml(CI_WORKFLOW)
    _assert_all_actions_pinned(ci, "ci.yml")

    shared_keys: dict[str, str] = {}
    for job_name in ("lint", "rust-tests", "python-tests"):
        job = ci["jobs"][job_name]
        rust_cache_steps = [
            step
            for step in job["steps"]
            if str(step.get("uses", "")).startswith("Swatinem/rust-cache@")
        ]
        assert len(rust_cache_steps) == 1, f"{job_name} must use Swatinem/rust-cache once"
        shared_key = rust_cache_steps[0].get("with", {}).get("shared-key")
        assert isinstance(shared_key, str) and shared_key, (
            f"{job_name} Swatinem/rust-cache must set shared-key"
        )
        shared_keys[job_name] = shared_key

    assert len(set(shared_keys.values())) == 3, (
        f"CI jobs must use distinct rust-cache shared-key values: {shared_keys}"
    )

    assert "CARGO_PROFILE_RELEASE_LTO" not in (ci["jobs"]["lint"].get("env") or {})
    assert ci["jobs"]["rust-tests"]["env"]["CARGO_PROFILE_RELEASE_LTO"] == "thin"
    assert ci["jobs"]["python-tests"]["env"]["CARGO_PROFILE_RELEASE_LTO"] == "thin"

    asset_keys: dict[str, str] = {}
    for job_name in ("lint", "rust-tests", "python-tests"):
        asset_steps = [
            step
            for step in ci["jobs"][job_name]["steps"]
            if str(step.get("uses", "")).startswith("actions/cache@")
            and "target/onnxruntime-cpu" in str(step.get("with", {}).get("path", ""))
        ]
        assert len(asset_steps) == 1, f"{job_name} must cache target/onnxruntime-cpu once"
        asset_keys[job_name] = asset_steps[0]["with"]["key"]

    assert asset_keys["rust-tests"] != asset_keys["python-tests"], (
        "rust-tests and python-tests must not share an asset cache key "
        "(--keep-deepfilter-sources collision)"
    )
    assert len(set(asset_keys.values())) == 3, f"CI asset cache keys must be distinct: {asset_keys}"

    rust_asset_step = next(
        step
        for step in ci["jobs"]["rust-tests"]["steps"]
        if str(step.get("uses", "")).startswith("actions/cache@")
        and "models" in str(step.get("with", {}).get("path", ""))
    )
    assert rust_asset_step.get("id") == "assets-cache"
    for os_name in ("Windows", "Linux"):
        hydrate_step = next(
            step
            for step in ci["jobs"]["rust-tests"]["steps"]
            if f"runner.os == '{os_name}'" in str(step.get("if", ""))
            and "fetch_release_assets.py" in step.get("run", "")
        )
        assert (
            hydrate_step.get("env", {}).get("ASSETS_CACHE_HIT")
            == "${{ steps.assets-cache.outputs.cache-hit }}"
        )
        assert "verify_release_assets.py" in hydrate_step["run"]
        assert "ASSETS_CACHE_HIT" in hydrate_step["run"]


def test_release_workflow_caches_dependencies_without_weakening_release_lto() -> None:
    text = RELEASE_WORKFLOW.read_text(encoding="utf-8")
    assert "CARGO_PROFILE_RELEASE_LTO" not in text, "release builds must keep full LTO"
    assert "CARGO_PROFILE_RELEASE_CODEGEN_UNITS" not in text, (
        "release builds must keep workspace codegen-units"
    )

    rel = _load_yaml(RELEASE_WORKFLOW)
    _assert_all_actions_pinned(rel, "release.yml")

    for job_name in ("build-windows", "build-linux"):
        steps = rel["jobs"][job_name]["steps"]
        setup_python = next(
            step for step in steps if str(step.get("uses", "")).startswith("actions/setup-python@")
        )
        assert setup_python.get("with", {}).get("cache") == "pip"
        assert setup_python.get("with", {}).get("cache-dependency-path") == "requirements/*.txt"

        rust_cache_steps = [
            step for step in steps if str(step.get("uses", "")).startswith("Swatinem/rust-cache@")
        ]
        assert len(rust_cache_steps) == 1, f"{job_name} must use Swatinem/rust-cache once"
        assert rust_cache_steps[0].get("with", {}).get("shared-key")

        asset_cache_steps = [
            step
            for step in steps
            if str(step.get("uses", "")).startswith("actions/cache@")
            and "models" in str(step.get("with", {}).get("path", ""))
            and "target/onnxruntime-cpu" in str(step.get("with", {}).get("path", ""))
        ]
        assert len(asset_cache_steps) == 1, f"{job_name} must cache hydrated runtime assets once"
        assert asset_cache_steps[0]["with"]["key"] == (
            "${{ runner.os }}-assets-rust-${{ hashFiles('release-assets.json') }}"
        )
