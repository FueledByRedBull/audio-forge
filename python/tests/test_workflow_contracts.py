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
    assert "build-support/deepfilter/Cargo.lock" in lint_runs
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
    assert "find . -mindepth 1" in verify_runs, "must reject unexpected nested files or directories"
    assert "sha256sum -c SHA256SUMS.txt" in verify_runs

    publish_runs = "\n".join(step.get("run", "") for step in rel["jobs"]["publish"]["steps"])
    assert "--event push --branch master" in publish_runs
    assert "sha256sum -c SHA256SUMS.txt" in publish_runs
    assert "--verify-tag" in publish_runs
    assert "release-artifacts/*" not in publish_runs, "publish must pass explicit verified release files"

    cleanup = _load_yaml(REPO_ROOT / ".github" / "workflows" / "cache-cleanup.yml")
    assert cleanup["jobs"]["cleanup"]["runs-on"] == "ubuntu-24.04"
