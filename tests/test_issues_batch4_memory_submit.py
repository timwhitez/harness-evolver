"""Regression tests for Batch 4 issues (#191, #192, #193, #197, #198, #199, #200)."""

from __future__ import annotations

import json
import subprocess
import sys
from argparse import Namespace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench.harbor_adapter import HLWorkerHarborAgent
from hl import submission_evidence as evidence
from hl import submit as submit_module
from hl.goals import GoalStore
from hl.loop import HLLoop
from hl.memory import FileSystemMemory
from hl.model_scope import model_scope_from_config
from hl.submit import SubmitConfig, SubmitGate
from hl.types import (
    RegressionSnapshot,
    TaskDifficulty,
    TaskDomain,
    TrialResult,
    TrialStatus,
    TrialSummary,
)
from scripts import run_campaign, submit_once
from tests.test_submit_evidence import trial as harbor_trial
from tests.test_submit_evidence import write_job


def _make_trial(
    task_id: str,
    *,
    trial_id: str | None = None,
    status: TrialStatus = TrialStatus.PASSED,
    score: float = 1.0,
    verified: bool = True,
    timestamp: datetime | None = None,
    error_log: list[str] | None = None,
    harbor_job_dir: str = "",
    model_config: dict | None = None,
) -> TrialResult:
    metadata: dict = {}
    if model_config is not None:
        metadata["model_config"] = dict(model_config)
    return TrialResult(
        trial_id=trial_id or f"{task_id}__001",
        task_id=task_id,
        task_domain=TaskDomain.SOFTWARE_ENGINEERING,
        task_difficulty=TaskDifficulty.EASY,
        status=status,
        score=score,
        verified=verified,
        timestamp=timestamp or datetime(2025, 1, 1, tzinfo=timezone.utc),
        error_log=list(error_log or []),
        harbor_job_dir=harbor_job_dir,
        metadata=metadata,
    )


class _SingleTaskRunner:
    def __init__(self, trial_result: TrialResult):
        self.trial_result = trial_result
        self.contexts: list[dict] = []

    def run(self, instruction: str, task_context: dict) -> TrialResult:
        self.contexts.append(dict(task_context))
        return self.trial_result.model_copy(deep=True)


# ─────────────────────────────────────────────────────────────────────────────
# Issue #191: Shared trials dir summary collision & campaign/run binding
# ─────────────────────────────────────────────────────────────────────────────


def test_issue_191_independent_loops_sharing_memory_do_not_overwrite_summary(tmp_path):
    memory = FileSystemMemory(base_path=str(tmp_path / "trials"))
    loop_a = HLLoop(memory=memory, goal_store=GoalStore(tmp_path / "goal_a.json"))
    loop_b = HLLoop(memory=memory, goal_store=GoalStore(tmp_path / "goal_b.json"))

    summary_a = loop_a.run_iteration(
        tasks=["alpha"],
        task_instructions={"alpha": "solve alpha"},
        task_contexts={"alpha": {}},
        agent_runner=_SingleTaskRunner(_make_trial("alpha", trial_id="alpha__1")),
    )
    summary_b = loop_b.run_iteration(
        tasks=["beta"],
        task_instructions={"beta": "solve beta"},
        task_contexts={"beta": {}},
        agent_runner=_SingleTaskRunner(_make_trial("beta", trial_id="beta__1")),
    )

    assert summary_a.summary_id != summary_b.summary_id
    loaded_a = memory.get_summary(summary_a.summary_id)
    loaded_b = memory.get_summary(summary_b.summary_id)
    assert loaded_a.trial_ids == ["alpha__1"]
    assert loaded_b.trial_ids == ["beta__1"]
    assert set(memory.list_summaries()) == {summary_a.summary_id, summary_b.summary_id}


def test_issue_191_campaign_scoped_summaries_and_resume_reuse(tmp_path):
    memory = FileSystemMemory(base_path=str(tmp_path / "trials"))
    loop_a = HLLoop(
        memory=memory,
        goal_store=GoalStore(tmp_path / "goal_a.json"),
        campaign_id="camp-a",
    )
    loop_b = HLLoop(
        memory=memory,
        goal_store=GoalStore(tmp_path / "goal_b.json"),
        campaign_id="camp-b",
    )

    sum_a1 = loop_a.run_iteration(
        tasks=["alpha"],
        task_instructions={"alpha": "a"},
        task_contexts={"alpha": {}},
        agent_runner=_SingleTaskRunner(
            _make_trial("alpha", trial_id="alpha__1", timestamp=datetime(2025, 1, 1, tzinfo=timezone.utc))
        ),
    )
    sum_b1 = loop_b.run_iteration(
        tasks=["beta"],
        task_instructions={"beta": "b"},
        task_contexts={"beta": {}},
        agent_runner=_SingleTaskRunner(
            _make_trial("beta", trial_id="beta__1", timestamp=datetime(2025, 1, 2, tzinfo=timezone.utc))
        ),
    )

    assert sum_a1.summary_id == "camp-a__summary_001"
    assert sum_b1.summary_id == "camp-b__summary_001"
    assert memory.get_summary(sum_a1.summary_id).trial_ids == ["alpha__1"]
    assert memory.get_summary(sum_b1.summary_id).trial_ids == ["beta__1"]

    # Simulate interrupted iteration 2 resume reusing the exact interrupted summary_id.
    state = run_campaign._new_campaign_state("camp-a", ["alpha"])
    state["summaries"] = [{"summary_id": sum_a1.summary_id, "trial_ids": ["alpha__1"]}]
    state["completed"] = [
        {"task_id": "alpha", "trial_id": "alpha__1", "summary_id": sum_a1.summary_id, "iteration": 1},
        {"task_id": "alpha", "trial_id": "alpha__2", "summary_id": "camp-a__summary_002", "iteration": 2},
    ]
    resumed_loop = HLLoop(
        memory=memory,
        goal_store=GoalStore(tmp_path / "goal_a.json"),
        campaign_id="camp-a",
    )
    resumed_loop.iteration = run_campaign._resume_loop_iteration_index(state)
    resumed_loop.resumed_summary_ids = run_campaign._resume_summary_ids_by_iteration(state)
    sum_a2 = resumed_loop.run_iteration(
        tasks=["alpha"],
        task_instructions={"alpha": "a"},
        task_contexts={"alpha": {}},
        agent_runner=_SingleTaskRunner(_make_trial("alpha", trial_id="alpha__2b")),
    )
    assert sum_a2.summary_id == "camp-a__summary_002"
    assert memory.get_latest_summary().summary_id == "camp-a__summary_002"


def test_issue_191_partial_round_restores_prior_receipt_once(tmp_path):
    memory = FileSystemMemory(base_path=str(tmp_path / "trials"))
    cfg = {"provider": "openai", "model": "gpt-5.4"}
    prior = _make_trial("alpha", status=TrialStatus.TIMEOUT, score=0, model_config=cfg)
    memory.record_trial(prior)
    sid = "camp__summary_005"
    state = {"completed": [
        {"task_id": "alpha", "trial_id": prior.trial_id, "summary_id": sid},
        {"summary_id": sid, "diagnostic": True},
        {"summary_id": "other", "trial_id": "unrelated"},
    ]}
    with pytest.raises(ValueError, match="model mismatch"):
        run_campaign._resume_summary_trials(state, memory, sid, ["beta"], "model=other")
    loop = HLLoop(memory=memory, goal_store=GoalStore(tmp_path / "goal.json"), campaign_id="camp")
    loop.iteration = 4
    loop.resumed_summary_ids = {5: sid}
    loop.resumed_trials = run_campaign._resume_summary_trials(
        state, memory, sid, ["beta"], model_scope_from_config(cfg)
    )
    runner = _SingleTaskRunner(_make_trial("beta", model_config=cfg))
    summary = loop.run_iteration(["beta"], {}, {}, runner)
    assert len(runner.contexts) == 1
    assert summary.trial_ids == [prior.trial_id, "beta__001"]
    assert summary.overall_score == 0.5
    assert not loop.resumed_trials


def test_issue_191_resume_after_last_trial_does_not_consume_next_rotation(tmp_path):
    memory = FileSystemMemory(base_path=str(tmp_path / "trials"))
    cfg = {"provider": "openai", "model": "gpt-5.4"}
    sid = "camp__summary_001"
    state = run_campaign._new_campaign_state("camp", ["a", "b", "c"])
    state["task_rotation"] = {"current": ["a", "b"], "next_cursor": 2, "cursor": 0}
    for task in ["a", "b"]:
        trial = _make_trial(task, model_config=cfg)
        memory.record_trial(trial)
        run_campaign._record_campaign_trial(state, trial, iteration=1, summary_id=sid)
        pending = run_campaign._unfinished_rotation_batch(state, {"enabled": True})
        assert pending == (["b"] if task == "a" else [])
    loop = HLLoop(memory=memory, goal_store=GoalStore(tmp_path / "goal.json"), campaign_id="camp")
    loop.resumed_summary_ids = {1: sid}
    loop.resumed_trials = run_campaign._resume_summary_trials(
        state, memory, sid, pending, model_scope_from_config(cfg)
    )
    summary = loop.run_iteration(pending, {}, {}, None)
    assert summary.trial_ids == ["a__001", "b__001"]
    assert state["task_rotation"]["cursor"] == 0


def test_issue_191_get_latest_summary_uses_timestamp_not_lexicographical_filename(tmp_path):
    memory = FileSystemMemory(base_path=str(tmp_path / "trials"))
    memory.record_summary(
        TrialSummary(
            summary_id="zzz_older",
            timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
            total_tasks=1,
        )
    )
    memory.record_summary(
        TrialSummary(
            summary_id="aaa_newer",
            timestamp=datetime(2025, 6, 1, tzinfo=timezone.utc),
            total_tasks=1,
        )
    )
    latest = memory.get_latest_summary()
    assert latest is not None
    assert latest.summary_id == "aaa_newer"


# ─────────────────────────────────────────────────────────────────────────────
# Issue #192: Regression snapshot filename normalization collisions
# ─────────────────────────────────────────────────────────────────────────────


def test_issue_192_colliding_task_names_store_and_read_independently(tmp_path):
    memory = FileSystemMemory(base_path=str(tmp_path / "trials"))
    scope = model_scope_from_config({"provider": "openai", "model": "gpt-5.4"})
    task_ids = [
        "a/b",
        "a_b",
        "a::b",
        "dataset_one/foo_bar",
        "dataset/one_foo_bar",
        "dataset_one::foo_bar",
    ]
    for idx, task_id in enumerate(task_ids):
        memory.save_regression(
            task_id,
            RegressionSnapshot(
                task_id=task_id,
                harness_version=f"0.1.{idx}",
                source_trial_id=f"trial_{idx}",
                model_scope=scope,
                validation_status="stable",
            ),
        )

    for idx, task_id in enumerate(task_ids):
        snap = memory.get_regression_snapshot(task_id, model_scope=scope)
        assert snap is not None
        assert snap.task_id == task_id
        assert snap.source_trial_id == f"trial_{idx}"

    all_snaps = memory.list_regression_snapshots(model_scope=scope)
    assert {s.task_id for s in all_snaps} == set(task_ids)


def test_issue_192_legacy_file_readable_for_matching_task_only_not_collider(tmp_path):
    memory = FileSystemMemory(base_path=str(tmp_path / "trials"))
    scope = model_scope_from_config({"provider": "openai", "model": "gpt-5.4"})
    legacy_path = memory._legacy_scoped_regression_path("a_b", scope)
    legacy_path.parent.mkdir(parents=True, exist_ok=True)
    legacy_path.write_text(
        RegressionSnapshot(
            task_id="a_b",
            harness_version="0.1.0",
            source_trial_id="legacy_ab",
            model_scope=scope,
            validation_status="stable",
        ).model_dump_json(indent=2),
        encoding="utf-8",
    )

    assert memory.get_regression_snapshot("a_b", model_scope=scope).source_trial_id == "legacy_ab"
    assert memory.get_regression_snapshot("a/b", model_scope=scope) is None
    assert memory.get_regression_snapshot("a::b", model_scope=scope) is None


# ─────────────────────────────────────────────────────────────────────────────
# Issue #193: Chronological trial ordering & aggregate inclusion
# ─────────────────────────────────────────────────────────────────────────────


def test_issue_193_list_trials_orders_chronologically_and_includes_aggregates(tmp_path):
    memory = FileSystemMemory(base_path=str(tmp_path / "trials"))
    memory.record_trial(
        _make_trial(
            "task",
            trial_id="task__zzz",
            status=TrialStatus.FAILED,
            score=0.0,
            verified=False,
            timestamp=datetime(2023, 5, 1, tzinfo=timezone.utc),
            error_log=["old 2023 failure"],
        )
    )
    memory.record_trial(
        _make_trial(
            "task",
            trial_id="task__aaa",
            status=TrialStatus.FAILED,
            score=0.0,
            verified=False,
            timestamp=datetime(2024, 5, 1, tzinfo=timezone.utc),
            error_log=["middle 2024 failure"],
        )
    )
    memory.record_trial(
        _make_trial(
            "task",
            trial_id="job__task__aggregate",
            status=TrialStatus.FAILED,
            score=0.0,
            verified=False,
            timestamp=datetime(2025, 5, 1, tzinfo=timezone.utc),
            error_log=["latest 2025 aggregate failure"],
        )
    )

    assert memory.list_trials("task") == [
        "task__zzz",
        "task__aaa",
        "job__task__aggregate",
    ]

    # HLLoop must inject the 2025 aggregate error, not 2023.
    runner = _SingleTaskRunner(
        _make_trial("task", trial_id="task__next", timestamp=datetime(2025, 6, 1, tzinfo=timezone.utc))
    )
    loop = HLLoop(memory=memory, goal_store=GoalStore(tmp_path / "goal.json"))
    loop.run_iteration(
        tasks=["task"],
        task_instructions={"task": "solve"},
        task_contexts={"task": {}},
        agent_runner=runner,
    )
    assert runner.contexts[0]["previous_errors"] == ["latest 2025 aggregate failure"]


def test_issue_193_compare_trials_latest_uses_chronological_timestamps(tmp_path):
    memory = FileSystemMemory(base_path=str(tmp_path / "trials"))
    memory.record_trial(
        _make_trial("t1", trial_id="z_2023", timestamp=datetime(2023, 1, 1, tzinfo=timezone.utc), score=0.0)
    )
    memory.record_trial(
        _make_trial("t1", trial_id="m_2024", timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc), score=0.5)
    )
    memory.record_trial(
        _make_trial("t1", trial_id="a_2025", timestamp=datetime(2025, 1, 1, tzinfo=timezone.utc), score=1.0)
    )

    completed = subprocess.run(
        [
            sys.executable,
            "scripts/compare_trials.py",
            "--latest",
            "--json",
            "--memory-path",
            str(tmp_path / "trials"),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(completed.stdout)
    assert payload["trial_a"] == "m_2024"
    assert payload["trial_b"] == "a_2025"


def test_issue_193_partial_pass_diagnostic_sees_aggregate_pass_history(tmp_path):
    memory = FileSystemMemory(base_path=str(tmp_path / "trials"))
    memory.record_trial(
        _make_trial(
            "flaky-task",
            trial_id="flaky-task__001",
            status=TrialStatus.FAILED,
            score=0.0,
            verified=False,
            timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
        )
    )
    memory.record_trial(
        _make_trial(
            "flaky-task",
            trial_id="job__flaky-task__aggregate",
            status=TrialStatus.PASSED,
            score=1.0,
            verified=True,
            timestamp=datetime(2025, 1, 1, tzinfo=timezone.utc),
        )
    )
    assert run_campaign._task_has_pass_and_fail_history(memory, "flaky-task") is True


# ─────────────────────────────────────────────────────────────────────────────
# Issue #197: HLWorkerHarborAgent produces valid ATIF trajectory.json
# ─────────────────────────────────────────────────────────────────────────────


def test_issue_197_adapter_writes_valid_atif_passing_inspect_job(tmp_path):
    job = write_job(tmp_path / "job", trials=[harbor_trial(task="task-a", attempt=1, reward=1.0)])
    agent_dir = job / "task-a__1" / "agent"
    (agent_dir / "trajectory.json").unlink()

    agent = HLWorkerHarborAgent(logs_dir=agent_dir, model_name="test-model")
    agent._write_trajectory(
        tool_calls=[
            {
                "tool": "bash",
                "tool_call_id": "tc_1",
                "arguments": {"command": "echo hi"},
                "output": "hi",
                "success": True,
            }
        ],
        trajectory=[
            {"type": "entrypoint_scan", "summary": "scanned /app"},
            {
                "type": "tool_call",
                "tool": "bash",
                "tool_call_id": "tc_1",
                "arguments": {"command": "echo hi"},
                "output": "hi",
                "success": True,
            },
            {"type": "assistant_message", "content": "ok"},
        ],
    )

    assert (agent_dir / "trajectory.jsonl").exists()
    assert (agent_dir / "trajectory.json").exists()

    job_evidence = evidence.inspect_job(job, require_atif=True)
    assert job_evidence.score == 1.0
    assert job_evidence.attempts_per_task == {"task-a": 1}


def test_issue_197_corrupted_atif_trajectory_is_still_rejected(tmp_path):
    job = write_job(tmp_path / "job", trials=[harbor_trial(task="task-a", attempt=1, reward=1.0)])
    agent_dir = job / "task-a__1" / "agent"
    (agent_dir / "trajectory.json").write_text('{"schema_version": "ATIF-v1.4", "steps": []}')

    with pytest.raises(evidence.EvidenceError, match="invalid ATIF trajectory"):
        evidence.inspect_job(job, require_atif=True)


# ─────────────────────────────────────────────────────────────────────────────
# Issue #198: Multi-task campaign does not auto-pick single-task job dir
# ─────────────────────────────────────────────────────────────────────────────


def test_issue_198_multitask_separate_jobs_fail_explicitly_without_best_job_dir(tmp_path):
    job_a = write_job(tmp_path / "job-a", trials=[harbor_trial(task="task-a", attempt=1, reward=1.0)])
    job_b = write_job(tmp_path / "job-b", trials=[harbor_trial(task="task-b", attempt=1, reward=1.0)])

    memory = FileSystemMemory(base_path=str(tmp_path / "trials"))
    memory.record_trial(_make_trial("task-a", trial_id="task-a__1", harbor_job_dir=str(job_a)))
    memory.record_trial(_make_trial("task-b", trial_id="task-b__1", harbor_job_dir=str(job_b)))
    summary = TrialSummary(
        summary_id="sum_001",
        total_tasks=2,
        passed=2,
        overall_score=1.0,
        trial_ids=["task-a__1", "task-b__1"],
    )
    args = Namespace(
        campaign_id="camp-198",
        best_job_dir=None,
        submit=False,
        submit_trigger_score=0.5,
        submit_min_tasks_evaluated=2,
        submit_min_attempts_per_task=1,
        submit_visibility=None,
        submit_share_org=None,
        submit_share_user=None,
        submit_share_yes=False,
    )
    trials_config = {
        "submit": {
            "enabled": True,
            "require_clean_git": False,
            "require_no_uncommitted_harness_diff": False,
        }
    }

    result = run_campaign._submit_after_summary(
        args=args,
        trials_config=trials_config,
        memory=memory,
        memory_path=tmp_path / "trials",
        summary=summary,
        full_regression_passed=True,
    )
    assert result.eligible is False
    assert any("separate per-task Harbor job directories" in r for r in result.reasons)
    assert not any("tasks_evaluated disagrees" in r for r in result.reasons)

    # Providing an explicit complete multi-task job succeeds on the same checks.
    combined_job = write_job(
        tmp_path / "job-all",
        trials=[
            harbor_trial(task="task-a", attempt=1, reward=1.0),
            harbor_trial(task="task-b", attempt=1, reward=1.0),
        ],
    )
    args.best_job_dir = str(combined_job)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(SubmitGate, "_harbor_auth_ok", lambda self: True)
        ok_result = run_campaign._submit_after_summary(
            args=args,
            trials_config=trials_config,
            memory=memory,
            memory_path=tmp_path / "trials",
            summary=summary,
            full_regression_passed=True,
        )
    assert ok_result.eligible is True, ok_result.reasons


# ─────────────────────────────────────────────────────────────────────────────
# Issue #199: No-patch full pre-regression propagation & evidence binding
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("has_snapshot", "pre_rc", "lane", "expected_passed", "write_receipt"),
    [
        (True, 0, "full", True, True),
        (True, 0, "full", False, False),
        (False, 0, "full", False, True),
        (True, 0, "smoke", False, False),
    ],
)
def test_issue_199_no_patch_iteration_full_regression_evidence(
    tmp_path,
    monkeypatch,
    has_snapshot,
    pre_rc,
    lane,
    expected_passed,
    write_receipt,
):
    memory_path = tmp_path / "trials"
    memory = FileSystemMemory(base_path=str(memory_path))
    model_cfg = {"provider": "openai", "model": "gpt-5.4"}
    scope = model_scope_from_config(model_cfg)
    if has_snapshot:
        memory.save_regression(
            "stable-task",
            RegressionSnapshot(
                task_id="stable-task",
                harness_version="0.1.0",
                source_trial_id="stable-task__0",
                model_scope=scope,
                validation_status="stable",
            ),
        )

    job_dir = write_job(tmp_path / "job-a", trials=[harbor_trial(task="task-a", attempt=1, reward=1.0)])
    reg_calls: list[list[str]] = []

    def fake_run_regression(argv):
        reg_calls.append(list(argv))
        if write_receipt:
            receipt = Path(argv[argv.index("--receipt-path") + 1])
            receipt.write_text(json.dumps({
                "lane": lane, "returncode": pre_rc, "model_scope": scope,
                "matched_snapshots": int(has_snapshot), "snapshots_verified": has_snapshot,
                "no_comparable_snapshots": not has_snapshot,
                "project_tests_ran": True, "project_tests_passed": True,
            }))
        return run_campaign.RegressionRunResult(returncode=pre_rc, failed_tasks=[], stdout="ok")

    captured_submit: list[bool] = []

    def fake_submit_after_summary(**kwargs):
        captured_submit.append(bool(kwargs["full_regression_passed"]))
        return SimpleNamespace(
            eligible=True,
            reasons=[],
            attempted=False,
            submitted=False,
            upload_skipped=False,
            terminal=False,
            command=[],
            intent_path="",
            result_path="",
            evidence={},
        )

    class FakeHarbor:
        def __init__(self, **kwargs):
            pass

        def build_command(self, task_id, agent_config, jobs_dir=None):
            return SimpleNamespace(
                job_dir=job_dir,
                config={},
                shell_command=lambda: f"harbor run {task_id}",
            )

        def run_task(self, task_id, agent_config, timeout_audit=None, jobs_dir=None):
            return _make_trial(
                task_id,
                trial_id=f"{task_id}__1",
                harbor_job_dir=str(job_dir),
                model_config=model_cfg,
            )

    monkeypatch.setattr("scripts.run_campaign._run_regression", fake_run_regression)
    monkeypatch.setattr("scripts.run_campaign._submit_after_summary", fake_submit_after_summary)
    monkeypatch.setattr("scripts.run_trial._require_worker_api_key", lambda *a, **kw: None)
    monkeypatch.setattr("scripts.run_trial.resolve_agent_config", lambda *a, **kw: dict(model_cfg))
    monkeypatch.setattr("bench.harbor.HarborRunner", FakeHarbor)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_campaign.py",
            "--task",
            "task-a",
            "--campaign-id",
            "camp-199",
            "--memory-path",
            str(memory_path),
            "--jobs-dir",
            str(tmp_path / "jobs"),
            "--regression-lane",
            lane,
            "--submit-check",
            "--skip-network-preflight",
            "--iterations",
            "1",
        ],
    )

    rc = run_campaign.main()
    assert rc == 0
    assert len(reg_calls) == 1
    assert captured_submit == [expected_passed]


def test_issue_199_regression_verified_full_evidence_rejects_no_snapshots_receipt(tmp_path):
    memory = FileSystemMemory(base_path=str(tmp_path / "trials"))
    scope = model_scope_from_config({"provider": "openai", "model": "gpt-5.4"})
    receipt = tmp_path / "receipt.json"
    receipt.write_text(
        json.dumps(
            {
                "lane": "full",
                "returncode": 0,
                "model_scope": scope,
                "matched_snapshots": 0,
                "no_comparable_snapshots": True,
                "snapshots_verified": False,
                "project_tests_ran": True,
                "project_tests_passed": True,
            }
        )
    )
    res = run_campaign.RegressionRunResult(returncode=0, failed_tasks=[], stdout="")
    assert (
        run_campaign._regression_verified_full_evidence(
            [res],
            receipt_paths=[receipt],
            lane="full",
            memory=memory,
            model_scope=scope,
        )
        is False
    )

    receipt.write_text(
        json.dumps(
            {
                "lane": "full",
                "returncode": 0,
                "model_scope": scope,
                "matched_snapshots": 2,
                "no_comparable_snapshots": False,
                "snapshots_verified": True,
                "project_tests_ran": True,
                "project_tests_passed": True,
            }
        )
    )
    assert (
        run_campaign._regression_verified_full_evidence(
            [res],
            receipt_paths=[receipt],
            lane="full",
            memory=memory,
            model_scope=scope,
        )
        is True
    )
    assert not run_campaign._regression_verified_full_evidence(
        [res, res], receipt_paths=[receipt, receipt], lane="full", memory=memory, model_scope=scope,
    )
    valid = json.loads(receipt.read_text())
    for invalid in ({"returncode": False}, {"matched_snapshots": "2", "snapshots_verified": 2}):
        receipt.write_text(json.dumps({**valid, **invalid}))
        assert not run_campaign._regression_verified_full_evidence(
            [res], receipt_paths=[receipt], lane="full", memory=memory, model_scope=scope,
        )



# ─────────────────────────────────────────────────────────────────────────────
# Issue #200: submit_once CLI non-zero exit & JSON flags on outcome_unknown
# ─────────────────────────────────────────────────────────────────────────────


def test_issue_200_submit_once_exit_code_and_payload_across_outcomes(tmp_path, monkeypatch):
    job = write_job(tmp_path / "job")
    config = SubmitConfig(
        enabled=True,
        trigger_score=0.0,
        min_tasks_evaluated=1,
        min_attempts_per_task=1,
        require_clean_git=False,
        require_no_uncommitted_harness_diff=False,
    )
    ns = Namespace(dry_run=False)

    # 1. Dry-run -> exit 0
    gate_dry = SubmitGate(config, submissions_dir=tmp_path / "sub_dry")
    monkeypatch.setattr(gate_dry, "_harbor_auth_ok", lambda: True)
    res_dry = gate_dry.submit_once(
        campaign_id="c-dry",
        best_job_dir=job,
        score=1.0,
        tasks_evaluated=1,
        full_regression_passed=True,
        dry_run=True,
    )
    assert submit_once._exit_code(res_dry, dry_run=True) == 0

    # 2. Explicit harbor_upload=False -> exit 0
    cfg_no_upload = SubmitConfig(
        enabled=True,
        harbor_upload=False,
        trigger_score=0.0,
        min_tasks_evaluated=1,
        min_attempts_per_task=1,
        require_clean_git=False,
        require_no_uncommitted_harness_diff=False,
    )
    gate_skip = SubmitGate(cfg_no_upload, submissions_dir=tmp_path / "sub_skip")
    res_skip = gate_skip.submit_once(
        campaign_id="c-skip",
        best_job_dir=job,
        score=1.0,
        tasks_evaluated=1,
        full_regression_passed=True,
        dry_run=False,
    )
    assert res_skip.upload_skipped is True
    assert submit_once._exit_code(res_skip, dry_run=False) == 0

    # 3. Successful upload -> exit 0
    gate_ok = SubmitGate(config, submissions_dir=tmp_path / "sub_ok")
    monkeypatch.setattr(gate_ok, "_harbor_auth_ok", lambda: True)
    monkeypatch.setattr(
        submit_module.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, "ok", ""),
    )
    res_ok = gate_ok.submit_once(
        campaign_id="c-ok",
        best_job_dir=job,
        score=1.0,
        tasks_evaluated=1,
        full_regression_passed=True,
        dry_run=False,
    )
    assert res_ok.submitted is True
    assert submit_once._exit_code(res_ok, dry_run=False) == 0
    payload_ok = submit_once._result_payload(res_ok, ns, config)
    assert payload_ok["outcome_unknown"] is False
    assert payload_ok["intent_persisted"] is True
    assert payload_ok["result_persistence_failed"] is False
    assert payload_ok["result_persisted"] is True

    # 4. Transport failure (outcome_unknown) -> non-zero exit & durable intent retained
    gate_unk = SubmitGate(config, submissions_dir=tmp_path / "sub_unk")
    monkeypatch.setattr(gate_unk, "_harbor_auth_ok", lambda: True)

    def _boom(*a, **kw):
        raise OSError("test transport failure")

    monkeypatch.setattr(submit_module.subprocess, "run", _boom)
    res_unk = gate_unk.submit_once(
        campaign_id="c-unk",
        best_job_dir=job,
        score=1.0,
        tasks_evaluated=1,
        full_regression_passed=True,
        dry_run=False,
    )
    assert res_unk.attempted is True
    assert res_unk.submitted is False
    assert res_unk.outcome_unknown is True
    assert res_unk.returncode is None
    assert submit_once._exit_code(res_unk, dry_run=False) == 1

    payload_unk = submit_once._result_payload(res_unk, ns, config)
    assert payload_unk["outcome_unknown"] is True
    assert payload_unk["intent_persisted"] is True
    assert payload_unk["result_persistence_failed"] is False
    assert Path(res_unk.intent_path).exists()

    # Once-per-campaign claim remains in place (no silent retry)
    retry = gate_unk.submit_once(
        campaign_id="c-unk",
        best_job_dir=job,
        score=1.0,
        tasks_evaluated=1,
        full_regression_passed=True,
        dry_run=False,
    )
    assert retry.eligible is False
    assert retry.attempted is False
