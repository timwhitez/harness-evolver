"""Regression tests for issues #175, #176, #177, #178, #179, #180, #195, #196."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench.harbor import HarborRunner
from bench.usage import USAGE_SCHEMA
from bench.worker_metrics import extract_trial_exclusive_usage
from hl.loop import HLLoop
from hl.memory import FileSystemMemory
from hl.model_scope import model_scope_from_config, model_scope_from_trial
from hl.system import HeuristicSystem
from hl.types import (
    RegressionSnapshot,
    TaskDifficulty,
    TaskDomain,
    TrialResult,
    TrialStatus,
    TrialSummary,
)
from meta.codex_update import CodexRunResult, CodexUpdateEngine
from meta.reviewer import PatchReviewResult
from scripts.run_campaign import (
    _invalidate_pending_regression_snapshots,
    _mark_pending_regression_snapshots_stable,
    _rollback_codex_update_after_failed_validation,
)


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )


def _init_repo(repo: Path) -> None:
    _git(repo, "init")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.invalid")


def _commit_all(repo: Path, message: str = "init") -> None:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", message)


def _attempt(
    name: str,
    reward: object,
    *,
    input_tokens: int = 10,
    cache_tokens: int | None = None,
    output_tokens: int = 5,
    model_info: dict[str, object] | None = None,
    usage_obs: dict[str, object] | None = None,
    task_name: str = "example-task",
) -> dict[str, object]:
    agent_result: dict[str, object] = {
        "n_input_tokens": input_tokens,
        "n_output_tokens": output_tokens,
    }
    if cache_tokens is not None:
        agent_result["n_cache_tokens"] = cache_tokens
    if usage_obs is not None:
        agent_result["metadata"] = {"token_usage_observation": usage_obs}
    record: dict[str, object] = {
        "trial_name": name,
        "task_name": task_name,
        "task_id": {"name": task_name, "path": f"/tasks/{task_name}"},
        "agent_result": agent_result,
        "verifier_result": {"rewards": {"reward": reward}},
    }
    if model_info is not None:
        record["agent_info"] = {"name": "hl-worker", "model_info": model_info}
    return record


def _write_job(
    job_dir: Path,
    attempts: list[dict[str, object]],
    *,
    top_level_override: dict[str, object] | None = None,
    write_subdirs: bool = True,
) -> None:
    job_dir.mkdir(parents=True, exist_ok=True)
    top = (
        dict(top_level_override)
        if top_level_override is not None
        else {
            "trial_results": attempts,
            "stats": {"n_completed_trials": len(attempts)},
        }
    )
    (job_dir / "result.json").write_text(json.dumps(top), encoding="utf-8")
    for attempt in attempts:
        tdir = job_dir / str(attempt["trial_name"])
        (tdir / "agent").mkdir(parents=True, exist_ok=True)
        (tdir / "agent" / "trajectory.jsonl").write_text(
            json.dumps({"type": "assistant_message", "content": "ok"}) + "\n",
            encoding="utf-8",
        )
        if write_subdirs:
            (tdir / "result.json").write_text(json.dumps(attempt), encoding="utf-8")


# ---------------------------------------------------------------------------
# Issue #175: Rejected patch double-rollback must not re-apply forward
# ---------------------------------------------------------------------------


def test_issue_175_rejected_patch_not_reapplied_and_preserves_baseline(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    target = repo / "harness" / "x.py"
    baseline = repo / "harness" / "baseline_dirty.py"
    target.parent.mkdir(parents=True)
    target.write_text("x=1\n", encoding="utf-8")
    baseline.write_text("b=1\n", encoding="utf-8")
    _commit_all(repo)

    # Local pre-existing baseline edit must survive rejected update rollback.
    baseline.write_text("b=2\n", encoding="utf-8")

    fake_codex = tmp_path / "fake_codex.py"
    fake_codex.write_text(
        f"#!/usr/bin/env python3\n"
        f"from pathlib import Path\n"
        f"Path({str(target)!r}).write_text('x=2\\n', encoding='utf-8')\n"
        f"raise SystemExit(1)\n",
        encoding="utf-8",
    )
    fake_codex.chmod(0o755)

    memory = FileSystemMemory(base_path=str(tmp_path / "trials"))
    engine = CodexUpdateEngine(
        repo_root=repo,
        codex_bin=str(fake_codex),
        events_dir=tmp_path / "trials" / "diffs",
        allow_dirty_baseline=True,
    )
    system = HeuristicSystem(update_engine=engine)
    loop = HLLoop(system=system, memory=memory)

    class FailingRunner:
        def run(self, instruction: str, context: dict[str, object]) -> TrialResult:
            return TrialResult(
                trial_id="t-fail-1",
                task_id=str(context["task_id"]),
                task_domain=TaskDomain.SOFTWARE_ENGINEERING,
                task_difficulty=TaskDifficulty.EASY,
                status=TrialStatus.FAILED,
                score=0.0,
                verified=True,
                error_log=["assertion failed"],
            )

    loop.run_iteration(
        tasks=["task-a"],
        task_instructions={"task-a": "fix it"},
        task_contexts={"task-a": {"task_id": "task-a"}},
        agent_runner=FailingRunner(),
    )

    assert engine._last_run is not None
    assert engine._last_run.review.accepted is False
    assert any("rolled back rejected Codex delta" in r for r in engine._last_run.review.reasons)
    assert target.read_text(encoding="utf-8") == "x=1\n"
    assert baseline.read_text(encoding="utf-8") == "b=2\n"

    # Calling rollback_last() again remains idempotent and never re-applies x=2.
    assert engine.rollback_last() is True
    assert target.read_text(encoding="utf-8") == "x=1\n"
    assert baseline.read_text(encoding="utf-8") == "b=2\n"


# ---------------------------------------------------------------------------
# Issue #176: Packet-bound rollback must not pop an unrelated patch off stack
# ---------------------------------------------------------------------------


def test_issue_176_packet_bound_rollback_targets_exact_diff_and_detects_conflict(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    file_x = repo / "harness" / "x.py"
    file_x.parent.mkdir(parents=True)
    file_x.write_text("x = 1\n", encoding="utf-8")
    _commit_all(repo)

    diffs_dir = tmp_path / "trials" / "diffs"
    engine = CodexUpdateEngine(repo_root=repo, events_dir=diffs_dir)

    # Apply P: edit harness/x.py
    file_x.write_text("x = 2\n", encoding="utf-8")
    diff_p = diffs_dir / "codex_packet_P" / "git.diff"
    diff_p.parent.mkdir(parents=True, exist_ok=True)
    diff_p.write_text(engine.reviewer.diff_text(["harness/x.py"]), encoding="utf-8")
    run_p = CodexRunResult(
        packet_path=str(diff_p.parent / "codex_update_packet.json"),
        events_path="",
        final_message_path="",
        diff_path=str(diff_p),
        exit_code=0,
        review=PatchReviewResult(accepted=True, changed_files=["harness/x.py"]),
    )

    # Apply Q (disjoint): add harness/y.py
    file_y = repo / "harness" / "y.py"
    file_y.write_text("y = 1\n", encoding="utf-8")
    diff_q = diffs_dir / "codex_packet_Q" / "git.diff"
    diff_q.parent.mkdir(parents=True, exist_ok=True)
    diff_q.write_text(engine.reviewer.diff_text(["harness/y.py"]), encoding="utf-8")
    run_q = CodexRunResult(
        packet_path=str(diff_q.parent / "codex_update_packet.json"),
        events_path="",
        final_message_path="",
        diff_path=str(diff_q),
        exit_code=0,
        review=PatchReviewResult(accepted=True, changed_files=["harness/y.py"]),
    )

    assert not engine.rollback_accepted(packet_id="codex_packet_P", diff_path=diff_q)
    engine._accepted_run_stack.extend([run_p, run_q])
    assert not engine.rollback_accepted(packet_id="codex_packet_P", diff_path=diff_q)
    assert engine._accepted_run_stack == [run_p, run_q]
    assert file_y.exists()
    memory = FileSystemMemory(base_path=str(tmp_path / "trials"))
    loop = SimpleNamespace(system=SimpleNamespace(update_engine=engine, patch_count=2))
    summary_p = SimpleNamespace(
        summary_id="summary_001",
        codex_update_packet_id="codex_packet_P",
        codex_update_diff_path=str(diff_p),
    )

    rolled_back = _rollback_codex_update_after_failed_validation(
        loop,
        memory,
        summary_p,
        reason="packet P regressed frontier",
    )

    assert rolled_back is True
    assert file_x.read_text(encoding="utf-8") == "x = 1\n"
    assert file_y.exists() and file_y.read_text(encoding="utf-8") == "y = 1\n"
    assert engine._accepted_run_stack == [run_q]

    # Dependent patch conflict: R edits y.py -> S modifies same line in y.py.
    # Rolling back R must fail closed without touching S or popping S.
    file_y.write_text("y = 2\n", encoding="utf-8")
    diff_r = diffs_dir / "codex_packet_R" / "git.diff"
    diff_r.parent.mkdir(parents=True, exist_ok=True)
    # Capture delta relative to y=1 -> y=2 via isolated snapshot.
    snap_r = {"harness/y.py": b"y = 1\n"}
    _, delta_r, _ = engine._isolated_delta(snap_r)
    diff_r.write_text(delta_r, encoding="utf-8")
    run_r = CodexRunResult(
        packet_path=str(diff_r.parent / "codex_update_packet.json"),
        events_path="",
        final_message_path="",
        diff_path=str(diff_r),
        exit_code=0,
        review=PatchReviewResult(accepted=True, changed_files=["harness/y.py"]),
    )
    snap_s = {"harness/y.py": b"y = 2\n"}
    file_y.write_text("y = 3\n", encoding="utf-8")
    diff_s = diffs_dir / "codex_packet_S" / "git.diff"
    diff_s.parent.mkdir(parents=True, exist_ok=True)
    _, delta_s, _ = engine._isolated_delta(snap_s)
    diff_s.write_text(delta_s, encoding="utf-8")
    run_s = CodexRunResult(
        packet_path=str(diff_s.parent / "codex_update_packet.json"),
        events_path="",
        final_message_path="",
        diff_path=str(diff_s),
        exit_code=0,
        review=PatchReviewResult(accepted=True, changed_files=["harness/y.py"]),
    )
    engine._accepted_run_stack.extend([run_r, run_s])
    summary_r = SimpleNamespace(
        summary_id="summary_002",
        codex_update_packet_id="codex_packet_R",
        codex_update_diff_path=str(diff_r),
    )

    conflict_rb = _rollback_codex_update_after_failed_validation(
        loop,
        memory,
        summary_r,
        reason="packet R regressed",
    )
    assert conflict_rb is False
    assert file_y.read_text(encoding="utf-8") == "y = 3\n"
    assert run_r in engine._accepted_run_stack
    assert run_s in engine._accepted_run_stack


# ---------------------------------------------------------------------------
# Issue #177: Candidate must not clobber existing stable snapshot before pass
# ---------------------------------------------------------------------------


def test_issue_177_preserves_stable_snapshot_across_pending_and_rollback(tmp_path: Path) -> None:
    memory = FileSystemMemory(base_path=str(tmp_path / "trials"))
    model_cfg = {"provider": "openai", "model": "gpt-5.4"}
    scope = model_scope_from_config(model_cfg)

    memory.save_regression(
        "task-existing",
        RegressionSnapshot(
            task_id="task-existing",
            harness_version="0.1.0",
            model_scope=scope,
            scope_config=model_cfg,
            source_trial_id="good",
            source_summary_id="summary_000",
            validation_status="stable",
            regression_runs=5,
        ),
    )

    existing_pass = TrialResult(
        trial_id="new-existing",
        task_id="task-existing",
        task_domain=TaskDomain.SOFTWARE_ENGINEERING,
        task_difficulty=TaskDifficulty.EASY,
        status=TrialStatus.PASSED,
        score=1.0,
        verified=True,
        model_used="gpt-5.4",
        metadata={"model_config": model_cfg},
    )
    first_time_pass = TrialResult(
        trial_id="new-first",
        task_id="task-first",
        task_domain=TaskDomain.SOFTWARE_ENGINEERING,
        task_difficulty=TaskDifficulty.EASY,
        status=TrialStatus.PASSED,
        score=1.0,
        verified=True,
        model_used="gpt-5.4",
        metadata={"model_config": model_cfg},
    )
    memory.record_trial(existing_pass)
    memory.record_trial(first_time_pass)

    loop = HLLoop(memory=memory)
    loop._save_regression_snapshots([existing_pass, first_time_pass], "summary_001")

    # Existing stable snapshot stays stable with original trial & run count.
    snap_existing = memory.get_regression_snapshot("task-existing", model_scope=scope)
    assert snap_existing is not None
    assert snap_existing.validation_status == "stable"
    assert snap_existing.source_trial_id == "good"
    assert snap_existing.regression_runs == 5
    assert snap_existing.pending_candidate is not None
    assert snap_existing.pending_candidate["source_trial_id"] == "new-existing"

    # First-time solved task is saved as pending.
    snap_first = memory.get_regression_snapshot("task-first", model_scope=scope)
    assert snap_first is not None
    assert snap_first.validation_status == "pending"

    summary = TrialSummary(
        summary_id="summary_001",
        trial_ids=["new-existing", "new-first"],
        total_tasks=2,
        passed=2,
    )
    _invalidate_pending_regression_snapshots(
        memory,
        summary,
        reason="post gate failed",
        include_stable=True,
    )

    # After rollback, existing task keeps stable/good/5; first-time task is invalidated.
    after_existing = memory.get_regression_snapshot("task-existing", model_scope=scope)
    assert after_existing is not None
    assert after_existing.validation_status == "stable"
    assert after_existing.source_trial_id == "good"
    assert after_existing.regression_runs == 5
    assert after_existing.pending_candidate is None

    after_first = memory.get_regression_snapshot("task-first", model_scope=scope)
    assert after_first is not None
    assert after_first.validation_status == "invalidated"

    # Also verify promote-then-later-rollback restores previous stable snapshot.
    loop._save_regression_snapshots([existing_pass], "summary_002")
    summary2 = TrialSummary(
        summary_id="summary_002",
        trial_ids=["new-existing"],
        total_tasks=1,
        passed=1,
    )
    _mark_pending_regression_snapshots_stable(memory, summary2)
    promoted = memory.get_regression_snapshot("task-existing", model_scope=scope)
    assert promoted is not None
    assert promoted.validation_status == "stable"
    assert promoted.source_trial_id == "new-existing"
    assert promoted.regression_runs == 5

    _invalidate_pending_regression_snapshots(
        memory,
        summary2,
        reason="next-round frontier rollback",
        include_stable=True,
    )
    restored = memory.get_regression_snapshot("task-existing", model_scope=scope)
    assert restored is not None
    assert restored.validation_status == "stable"
    assert restored.source_trial_id == "good"
    assert restored.regression_runs == 5


# ---------------------------------------------------------------------------
# Issue #178: Invalid Harbor rewards must not verify/pass or crash parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_reward",
    [True, False, "1", 2, -0.5, float("nan"), float("inf"), "bad", {"a": 1}, [1], None],
)
@pytest.mark.parametrize("attempt_count", [1, 2])
def test_issue_178_invalid_rewards_fail_closed_without_crashing(
    tmp_path: Path,
    bad_reward: object,
    attempt_count: int,
) -> None:
    job_dir = tmp_path / f"job_{attempt_count}"
    attempts = [
        _attempt(f"example-task__attempt-{i}", bad_reward)
        for i in range(attempt_count)
    ]
    _write_job(job_dir, attempts)

    result = HarborRunner().parse_job_dir(job_dir, task_id="example-task")
    assert result.verified is False
    assert result.status != TrialStatus.PASSED
    assert result.score == 0.0

    # Also verify missing top-level result.json (recovery path).
    (job_dir / "result.json").unlink()
    recovered = HarborRunner().parse_job_dir(job_dir, task_id="example-task")
    assert recovered.verified is False
    assert recovered.status != TrialStatus.PASSED

    # Must never create a regression snapshot.
    memory = FileSystemMemory(base_path=str(tmp_path / "trials"))
    loop = HLLoop(memory=memory)
    loop._save_regression_snapshots([result, recovered], "summary_001")
    assert memory.list_regression_snapshots() == []


def test_issue_178_valid_reward_txt_and_invalid_reward_txt(tmp_path: Path) -> None:
    job_ok = tmp_path / "job_ok"
    attempt = _attempt("example-task__1", 0.0)
    attempt["verifier_result"] = {"rewards": {}}
    _write_job(job_ok, [attempt])
    missing = HarborRunner().parse_job_dir(job_ok, task_id="example-task")
    assert not missing.verified
    assert missing.metadata["invalid_verifier_reward"] is True
    verifier_dir = job_ok / "example-task__1" / "verifier"
    verifier_dir.mkdir(parents=True)
    (verifier_dir / "reward.txt").write_text("1.0\n", encoding="utf-8")

    ok = HarborRunner().parse_job_dir(job_ok, task_id="example-task")
    assert ok.verified is True
    assert ok.status == TrialStatus.PASSED
    assert ok.score == 1.0

    (verifier_dir / "reward.txt").write_text("2.5\n", encoding="utf-8")
    bad = HarborRunner().parse_job_dir(job_ok, task_id="example-task")
    assert bad.verified is False
    assert bad.status == TrialStatus.ERROR
    assert bad.score == 0.0


# ---------------------------------------------------------------------------
# Issue #179: Conflicting multi-model attempts must not create single-model pass
# ---------------------------------------------------------------------------


def test_issue_179_multi_model_and_config_conflict_refuse_single_model_regression(
    tmp_path: Path,
) -> None:
    a0 = _attempt("example-task__0", 1.0, model_info={"provider": "p", "name": "model-0"})
    a1 = _attempt("example-task__1", 1.0, model_info={"provider": "p", "name": "model-1"})

    job_fwd = tmp_path / "job_fwd"
    _write_job(job_fwd, [a0, a1])
    res_fwd = HarborRunner().parse_job_dir(job_fwd, task_id="example-task")

    job_rev = tmp_path / "job_rev"
    _write_job(job_rev, [a1, a0])
    res_rev = HarborRunner().parse_job_dir(job_rev, task_id="example-task")

    for res in (res_fwd, res_rev):
        assert res.model_used == "multiple"
        assert res.verified is False
        assert res.status == TrialStatus.ERROR
        assert res.metadata["model_identity_conflict"] is True
        assert res.metadata["model_config"] == {}
        assert model_scope_from_trial(res) == ""

    memory = FileSystemMemory(base_path=str(tmp_path / "trials"))
    HLLoop(memory=memory)._save_regression_snapshots([res_fwd, res_rev], "summary_001")
    assert memory.list_regression_snapshots() == []

    # Same-model attempts still pass normally.
    same0 = _attempt("example-task__0", 1.0, model_info={"provider": "p", "name": "model-0"})
    same1 = _attempt("example-task__1", 1.0, model_info={"provider": "p", "name": "model-0"})
    job_same = tmp_path / "job_same"
    _write_job(job_same, [same0, same1])
    res_same = HarborRunner().parse_job_dir(job_same, task_id="example-task")
    assert res_same.verified is True
    assert res_same.status == TrialStatus.PASSED
    assert res_same.metadata["model_identity_conflict"] is False
    assert model_scope_from_trial(res_same) != ""

    # Explicit agent_config conflicting with recorded attempt model is rejected.
    res_cfg_conflict = HarborRunner().parse_job_dir(
        job_same,
        task_id="example-task",
        agent_config={"provider": "p", "model": "other-model"},
    )
    assert res_cfg_conflict.verified is False
    assert res_cfg_conflict.status == TrialStatus.ERROR
    assert res_cfg_conflict.metadata["model_identity_conflict"] is True
    assert model_scope_from_trial(res_cfg_conflict) == ""


# ---------------------------------------------------------------------------
# Issue #180: full lane must run project tests even with 0 comparable snapshots
# ---------------------------------------------------------------------------


def test_issue_180_full_lane_runs_project_tests_when_no_snapshots(tmp_path: Path) -> None:
    memory_dir = tmp_path / "empty_trials"
    memory_dir.mkdir()
    receipt = tmp_path / "receipt.json"

    failing = subprocess.run(
        [
            sys.executable,
            "scripts/regression_check.py",
            "--lane",
            "full",
            "--memory-path",
            str(memory_dir),
            "--project-test-command",
            "false",
            "--receipt-path",
            str(receipt),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert failing.returncode != 0
    payload = json.loads(receipt.read_text(encoding="utf-8"))
    assert payload["no_comparable_snapshots"] is True
    assert payload["snapshots_verified"] is False
    assert payload["project_tests_ran"] is True
    assert payload["project_tests_passed"] is False

    passing = subprocess.run(
        [
            sys.executable,
            "scripts/regression_check.py",
            "--lane",
            "full",
            "--memory-path",
            str(memory_dir),
            "--project-test-command",
            "true",
            "--receipt-path",
            str(receipt),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert passing.returncode == 0
    payload_ok = json.loads(receipt.read_text(encoding="utf-8"))
    assert payload_ok["no_comparable_snapshots"] is True
    assert payload_ok["snapshots_verified"] is False
    assert payload_ok["project_tests_ran"] is True
    assert payload_ok["project_tests_passed"] is True

    # Dry-run still succeeds without running `false`.
    dry = subprocess.run(
        [
            sys.executable,
            "scripts/regression_check.py",
            "--lane",
            "full",
            "--dry-run",
            "--memory-path",
            str(memory_dir),
            "--project-test-command",
            "false",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry.returncode == 0


# ---------------------------------------------------------------------------
# Issue #195: Duplicate trial_results and explicitly incomplete jobs
# ---------------------------------------------------------------------------


def test_issue_195_deduplicates_identical_attempts_and_rejects_incomplete_job(
    tmp_path: Path,
) -> None:
    single = _attempt("example-task__1", 1.0, input_tokens=10, output_tokens=5)
    dup_job = tmp_path / "dup_job"
    _write_job(dup_job, [single, dict(single)])

    res_dup = HarborRunner().parse_job_dir(dup_job, task_id="example-task")
    assert res_dup.token_usage == {"input": 10, "output": 5}
    assert res_dup.metadata["attempts_observed_for_task"] == 1
    assert res_dup.metadata["duplicate_trial_results_deduplicated"] == 1

    # Explicitly incomplete single-task job must not register as verified pass.
    a1 = _attempt("example-task__1", 1.0)
    a2 = _attempt("example-task__2", 1.0)
    inc_job = tmp_path / "inc_job"
    _write_job(
        inc_job,
        [a1, a2],
        top_level_override={
            "trial_results": [a1, a2],
            "n_total_trials": 5,
            "finished_at": None,
            "stats": {"n_completed_trials": 2, "n_running_trials": 3},
        },
    )
    res_inc = HarborRunner().parse_job_dir(inc_job, task_id="example-task")
    assert res_inc.verified is False
    assert res_inc.status != TrialStatus.PASSED
    assert res_inc.metadata["job_incomplete"] is True
    assert res_inc.metadata["attempt_count"] == 2

    # Multi-task complete job: global n_total_trials=4, task-a has 2 attempts, task-b has 2.
    b1 = _attempt("other-task__1", 1.0, task_name="other-task")
    b2 = _attempt("other-task__2", 1.0, task_name="other-task")
    multi_job = tmp_path / "multi_job"
    _write_job(
        multi_job,
        [a1, a2, b1, b2],
        top_level_override={
            "trial_results": [a1, a2, b1, b2],
            "n_total_trials": 4,
            "finished_at": "2026-12-01T00:00:00Z",
            "stats": {"n_completed_trials": 4, "n_running_trials": 0},
        },
    )
    res_multi = HarborRunner().parse_job_dir(multi_job, task_id="example-task")
    assert res_multi.verified is True
    assert res_multi.status == TrialStatus.PASSED
    assert res_multi.metadata["attempt_count"] == 2


# ---------------------------------------------------------------------------
# Issue #196: Usage observation propagation across normal and recovery paths
# ---------------------------------------------------------------------------


def test_issue_196_usage_observation_not_upgraded_and_preserved_on_recovery(
    tmp_path: Path,
) -> None:
    complete_obs = {"schema": USAGE_SCHEMA, "status": "complete", "unknown_fields": []}
    incomplete_obs = {
        "schema": USAGE_SCHEMA,
        "status": "incomplete",
        "unknown_fields": ["cache"],
        "diagnostics": ["missing_cache"],
    }

    job_incomplete = tmp_path / "job_incomplete_usage"
    _write_job(
        job_incomplete,
        [
            _attempt("example-task__1", 1.0, input_tokens=10, cache_tokens=8, output_tokens=5, usage_obs=complete_obs),
            _attempt("example-task__2", 1.0, input_tokens=10, cache_tokens=8, output_tokens=5, usage_obs=incomplete_obs),
        ],
    )
    agg_inc = HarborRunner().parse_job_dir(job_incomplete, task_id="example-task")
    assert agg_inc.metadata["token_usage_observation"]["status"] == "incomplete"
    assert "cache" in agg_inc.metadata["token_usage_observation"]["unknown_fields"]
    assert "cache" not in agg_inc.token_usage
    assert agg_inc.metadata["token_usage_coverage"]["observed_subtotals"]["cache"] == 16
    exact, _raw, reason = extract_trial_exclusive_usage(agg_inc)
    assert exact is None
    assert reason == "missing_cache_breakdown"

    # Recovery path (missing top-level result.json) must preserve complete v1 usage observation.
    job_rec = tmp_path / "job_recovery_usage"
    _write_job(
        job_rec,
        [
            _attempt("example-task__1", 1.0, input_tokens=10, cache_tokens=8, output_tokens=5, usage_obs=complete_obs),
            _attempt("example-task__2", 1.0, input_tokens=10, cache_tokens=8, output_tokens=5, usage_obs=complete_obs),
        ],
    )
    (job_rec / "result.json").unlink()
    agg_rec = HarborRunner().parse_job_dir(job_rec, task_id="example-task")
    assert agg_rec.metadata["token_usage_observation"]["schema"] == USAGE_SCHEMA
    assert agg_rec.metadata["token_usage_observation"]["status"] == "complete"
    exact_rec, _raw_rec, status_rec = extract_trial_exclusive_usage(agg_rec)
    assert exact_rec == {"uncached_input": 20, "cached_input": 16, "output": 10}
    assert status_rec == "complete"
