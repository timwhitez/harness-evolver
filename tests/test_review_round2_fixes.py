"""Regression tests for all 12 defects identified in Independent Review Round 2."""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench._harbor_adapter_issue16_base import sanitize_worker_previous_errors
from bench.agent import HLAgent
from bench.harbor import HarborRunner
from harness.tools.registry import ToolRegistry
from harness.tools.todo import TodoReadTool, TodoStore, TodoWriteTool
from hl.frontier import evaluate_candidate_promotion, update_frontier
from hl.goals import GoalStore
from hl.loop import HLLoop, run_two_speed_validation_funnel
from hl.memory import FileSystemMemory
from hl.model_scope import model_scope_from_config
from hl.types import (
    TaskDifficulty,
    TaskDomain,
    TrialResult,
    TrialStatus,
    TrialSummary,
)
from meta.codex_update import CodexUpdateEngine
from scripts import run_campaign
from tests.test_harbor_attempt_aggregation import _attempt, _write_job, _write_per_trial_results


def _trial(
    task_id: str,
    *,
    trial_id: str | None = None,
    status: TrialStatus = TrialStatus.PASSED,
    score: float = 1.0,
    verified: bool = True,
    model_used: str = "gpt-5.4",
    token_usage: dict | None = None,
    metadata: dict | None = None,
    timestamp: datetime | None = None,
) -> TrialResult:
    return TrialResult(
        trial_id=trial_id or f"{task_id}__1",
        task_id=task_id,
        task_domain=TaskDomain.SOFTWARE_ENGINEERING,
        task_difficulty=TaskDifficulty.EASY,
        status=status,
        score=score,
        verified=verified,
        model_used=model_used,
        token_usage=dict(token_usage or {"input": 1000, "cache": 0, "output": 100}),
        metadata=dict(metadata or {}),
        timestamp=timestamp or datetime(2025, 1, 1, tzinfo=timezone.utc),
    )


# A1. [P1] #179/#172: Harbor BaseAgent._init_model_info splits responses/*, chat/*, openrouter
@pytest.mark.parametrize(
    ("agent_config", "obs_provider", "obs_name"),
    [
        ({"provider": "openai", "model": "responses/gpt-5.4"}, "responses", "gpt-5.4"),
        ({"provider": "openai_compatible", "model": "responses/gpt-5.4"}, "responses", "gpt-5.4"),
        ({"provider": "openai", "model": "chat/gpt-5.5"}, "chat", "gpt-5.5"),
        ({"provider": "openai", "model": "chat/completions/gpt-5.5"}, "chat", "completions/gpt-5.5"),
        ({"provider": "openrouter", "model": "openai/gpt-5.4"}, "openai", "gpt-5.4"),
        (
            {"provider": "openrouter", "model": "openrouter/anthropic/claude-3.7-sonnet"},
            "openrouter",
            "anthropic/claude-3.7-sonnet",
        ),
    ],
)
def test_r2_a1_harbor_api_prefixed_and_openrouter_models_pass(
    tmp_path,
    agent_config,
    obs_provider,
    obs_name,
):
    job_dir = tmp_path / "job"
    att = _attempt("example-task__1", 1.0, input_tokens=10, output_tokens=5, cost_usd=0.01)
    att["agent_info"] = {
        "name": "hl-worker",
        "model_info": {"provider": obs_provider, "name": obs_name},
    }
    _write_job(job_dir, [att])
    res = HarborRunner().parse_job_dir(job_dir, task_id="example-task", agent_config=agent_config)
    assert res.status == TrialStatus.PASSED
    assert res.verified is True
    assert res.metadata["model_identity_conflict"] is False


# A2. [P2] #179: Single-attempt conflict fails applicability & promotion as insufficient_evidence (not quality regression)
def test_r2_a2_single_attempt_conflict_rejected_as_incomparable_not_quality_regression(tmp_path):
    job_dir = tmp_path / "job"
    att = _attempt("example-task__1", 1.0, input_tokens=10, output_tokens=5, cost_usd=0.01)
    att["agent_result"]["n_cache_tokens"] = 0
    att["agent_result"]["metadata"] = {
        "token_usage_observation": {
            "schema": "worker_usage_v1_exclusive_input",
            "status": "complete",
            "unknown_fields": [],
        }
    }
    att["agent_info"] = {
        "name": "hl-worker",
        "model_info": {"provider": "anthropic", "name": "claude-sonnet-4-6"},
    }
    _write_job(job_dir, [att])
    res = HarborRunner().parse_job_dir(
        job_dir,
        task_id="example-task",
        agent_config={"provider": "openai", "model": "gpt-5.4"},
    )
    assert res.status == TrialStatus.ERROR
    assert res.verified is False
    assert res.metadata["model_identity_conflict"] is True

    base = _trial(
        "example-task",
        model_used="openai/gpt-5.4",
        metadata={
            "harbor_task_id": {"name": "example-task", "path": "/tasks/example-task"},
            "model_config": {"provider": "openai", "model": "gpt-5.4"},
            "token_usage_observation": {
                "schema": "worker_usage_v1_exclusive_input",
                "status": "complete",
                "unknown_fields": [],
            },
        },
    )
    dec = evaluate_candidate_promotion([base], [res])
    assert dec.promoted is False
    assert dec.classification.value == "insufficient_evidence"
    assert any("model_identity_conflict" in r or "worker_config" in r for r in dec.reasons)


# A3. [P2] #183: Custom tool_registry + prepopulated todo_store preserves items
def test_r2_a3_custom_registry_with_prepopulated_todo_store_preserves_items():
    registry = ToolRegistry()
    empty_tool_store = TodoStore()
    registry.register(TodoReadTool(store=empty_tool_store))
    registry.register(TodoWriteTool(store=empty_tool_store))

    prepopulated = TodoStore()
    prepopulated.replace([{"id": "1", "content": "must finish step 1", "status": "pending"}])
    agent = HLAgent(tool_registry=registry, todo_store=prepopulated)
    agent._initialize_run_state("do task", {"task_id": "task-a"})

    assert len(agent.todo_store.items) == 1
    assert agent.todo_store.items[0].content == "must finish step 1"
    assert registry.get("todo_read").store is prepopulated
    assert registry.get("todo_write").store is prepopulated


# A4. [P2] #195: Unrelated top-level subdir recovery deduplicates & checks n_attempts
def test_r2_a4_unrelated_top_level_recovery_deduplicates_and_checks_attempts(tmp_path):
    job_dir = tmp_path / "job"
    other = _attempt("other__1", 1.0, input_tokens=5, output_tokens=2, cost_usd=0.01)
    other["task_name"] = "other"
    other["task_id"] = {"name": "other"}
    _write_job(job_dir, [other])

    # Write 2 subdirs with identical trial_name="task-a__1"
    att = _attempt("task-a__1", 1.0, input_tokens=10, output_tokens=5, cost_usd=0.01)
    att["task_name"] = "task-a"
    att["task_id"] = {"name": "task-a"}
    for dname in ("sub1", "sub2"):
        d = job_dir / dname
        d.mkdir(parents=True, exist_ok=True)
        (d / "result.json").write_text(json.dumps(att))

    res = HarborRunner().parse_job_dir(
        job_dir,
        task_id="task-a",
        agent_config={"n_attempts": 2},
    )
    assert res.verified is False
    assert res.metadata["job_incomplete"] is True
    assert res.metadata["attempts_observed_for_task"] == 1
    assert res.token_usage.get("input") == 10


# A5. [P3] #176: Stack-backed rollback resolves relative diff_path against self.repo_root
def test_r2_a5_stack_rollback_resolves_relative_diff_when_cwd_differs(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
    (repo / "harness").mkdir()
    (repo / "harness" / "x.py").write_text("x = 1\n")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    (repo / "harness" / "x.py").write_text("x = 2\n")
    diff_text = subprocess.run(
        ["git", "diff", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout
    diff_rel = Path("trials/diffs/codex_packet_1/git.diff")
    (repo / diff_rel).parent.mkdir(parents=True, exist_ok=True)
    (repo / diff_rel).write_text(diff_text)

    engine = CodexUpdateEngine(repo_root=repo)
    fake_run = SimpleNamespace(
        diff_path=str(diff_rel),
        packet_path="",
        events_path="",
        summary_path="",
        rolled_back=False,
        rollback_attempted=False,
    )
    engine._accepted_run_stack.append(fake_run)

    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)
    assert engine.rollback_accepted(packet_id="codex_packet_1", diff_path=str(diff_rel)) is True
    assert (repo / "harness" / "x.py").read_text() == "x = 1\n"


# A6. [P3] #172/#194: _agent_kwargs checks agent_type as well as agent
def test_r2_a6_non_hl_worker_agent_type_does_not_receive_api_or_previous_errors():
    cmd = HarborRunner().build_command(
        "task-a",
        {"agent_type": "oracle", "api": "responses", "previous_errors": ["hint"]},
    )
    joined = " ".join(cmd.argv)
    assert "api=responses" not in joined
    assert "previous_errors=" not in joined


# B1. [P1] #194: Multi-attempt aggregated Harbor verifier logs must NOT leak into Worker previous_errors
def test_r2_b1_multi_attempt_aggregated_verifier_logs_stripped(tmp_path):
    job_dir = tmp_path / "job"
    a1 = _attempt("example-task__1", 0.0, input_tokens=10, output_tokens=5, cost_usd=0.01)
    a2 = _attempt("example-task__2", 0.0, input_tokens=10, output_tokens=5, cost_usd=0.01)
    _write_job(job_dir, [a1, a2])
    for name in ("example-task__1", "example-task__2"):
        vdir = job_dir / name / "verifier"
        vdir.mkdir(parents=True, exist_ok=True)
        (vdir / "check.log").write_text("HIDDEN_VERIFIER_SECRET: expected checksum 9f86d081884c")

    agg = HarborRunner().parse_job_dir(job_dir, task_id="example-task")
    memory = FileSystemMemory(base_path=str(tmp_path / "trials"))
    memory.record_trial(agg)

    captured = []

    class CaptureRunner:
        def run(self, instruction, ctx):
            captured.append(dict(ctx))
            return _trial("example-task", trial_id="example-task__next")

    loop = HLLoop(memory=memory, goal_store=GoalStore(tmp_path / "goal.json"))
    loop.run_iteration(
        tasks=["example-task"],
        task_instructions={"example-task": "solve"},
        task_contexts={"example-task": {}},
        agent_runner=CaptureRunner(),
    )
    prev = captured[0].get("previous_errors") or []
    assert all("HIDDEN_VERIFIER_SECRET" not in item for item in prev)
    assert all("check.log" not in item for item in prev)
    # Direct sanitize_worker_previous_errors must also strip attempt-prefixed verifier log headers
    direct = sanitize_worker_previous_errors(
        ["[example-task__1] ## check.log HIDDEN_VERIFIER_SECRET: expected checksum 9f86d081884c"],
        task_id="example-task",
    )
    assert direct == []


# B2. [P1] #188: Two-speed baseline resolution must NOT select post-update regression_* trials
def test_r2_b2_two_speed_baselines_exclude_post_update_regression_trials(tmp_path):
    memory = FileSystemMemory(base_path=str(tmp_path / "trials"))
    scope_cfg = {"provider": "openai", "model": "gpt-5.4"}
    scope = model_scope_from_config(scope_cfg)
    obs = {
        "schema": "worker_usage_v1_exclusive_input",
        "status": "complete",
        "unknown_fields": [],
    }
    for tid in ("diag-1", "hold-1"):
        memory.record_trial(
            _trial(
                tid,
                trial_id=f"{tid}__pre",
                token_usage={"input": 1000, "cache": 0, "output": 100},
                metadata={"model_config": scope_cfg, "token_usage_observation": obs},
                timestamp=datetime(2025, 1, 1, 10, 0, tzinfo=timezone.utc),
            )
        )
        # Newer post-update regression_check trial with 5x bloated cost
        memory.record_trial(
            _trial(
                tid,
                trial_id=f"regression_123_{tid}__1",
                token_usage={"input": 5000, "cache": 0, "output": 500},
                metadata={"model_config": scope_cfg, "token_usage_observation": obs},
                timestamp=datetime(2025, 1, 1, 10, 5, tzinfo=timezone.utc),
            )
        )

    selected = run_campaign._resolve_two_speed_stage_baselines(
        memory,
        ["diag-1", "hold-1"],
        model_scope=scope,
    )
    assert [t.trial_id for t in selected] == ["diag-1__pre", "hold-1__pre"]


# B3. [P2] #187/#188: Reject unscoped / model_identity_conflict baselines & one-sided missing dims
def test_r2_b3_rejects_unscoped_conflict_and_one_sided_missing_dimensions(tmp_path):
    memory = FileSystemMemory(base_path=str(tmp_path / "trials"))
    scope_cfg = {"provider": "openai", "model": "gpt-5.4"}
    scope = model_scope_from_config(scope_cfg)
    obs = {
        "schema": "worker_usage_v1_exclusive_input",
        "status": "complete",
        "unknown_fields": [],
    }
    memory.record_trial(
        _trial(
            "t1",
            trial_id="older_scoped",
            token_usage={"input": 1000, "cache": 0, "output": 100},
            metadata={"model_config": scope_cfg, "token_usage_observation": obs},
            timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
        )
    )
    memory.record_trial(
        _trial(
            "t1",
            trial_id="newer_unscoped",
            model_used="",
            token_usage={"input": 9999, "cache": 0, "output": 999},
            metadata={"token_usage_observation": obs},
            timestamp=datetime(2025, 1, 1, tzinfo=timezone.utc),
        )
    )
    memory.record_trial(
        _trial(
            "t1",
            trial_id="newer_conflict",
            model_used="multiple",
            token_usage={"input": 9999, "cache": 0, "output": 999},
            metadata={"model_identity_conflict": True, "token_usage_observation": obs},
            timestamp=datetime(2025, 2, 1, tzinfo=timezone.utc),
        )
    )
    selected = run_campaign._resolve_two_speed_stage_baselines(memory, ["t1"], model_scope=scope)
    assert [t.trial_id for t in selected] == ["older_scoped"]

    # evaluate_candidate_promotion rejects model_identity_conflict and one-sided missing model
    c_multi_a = _trial(
        "a",
        model_used="multiple",
        token_usage={"input": 1000, "cache": 0, "output": 100},
        metadata={"model_identity_conflict": True, "token_usage_observation": obs},
    )
    c_multi_b = _trial(
        "a",
        model_used="multiple",
        token_usage={"input": 500, "cache": 0, "output": 50},
        metadata={"model_identity_conflict": True, "token_usage_observation": obs},
    )
    dec_conflict = evaluate_candidate_promotion([c_multi_a], [c_multi_b])
    assert dec_conflict.promoted is False

    base_known = _trial(
        "a",
        model_used="gpt-5.4",
        token_usage={"input": 1000, "cache": 0, "output": 100},
        metadata={"model_config": scope_cfg, "token_usage_observation": obs},
    )
    cand_unknown = _trial(
        "a",
        model_used="",
        token_usage={"input": 500, "cache": 0, "output": 50},
        metadata={"token_usage_observation": obs},
    )
    dec_one_sided = evaluate_candidate_promotion([base_known], [cand_unknown])
    assert dec_one_sided.promoted is False


# B4. [P2] #185: Cross-stage ds1/a vs a and wrong-dataset other_ds/a receipts rejected
def test_r2_b4_two_speed_rejects_qualified_vs_bare_overlap_and_wrong_dataset():
    r_overlap = run_two_speed_validation_funnel(
        diagnostic_slice_tasks=["ds1/a"],
        held_out_tasks=["a"],
        holdout_fraction=0,
        diagnostic_runner=lambda _: [_trial("ds1/a")],
        held_out_runner=lambda _: [_trial("ds1/a")],
    )
    assert r_overlap.promoted is False
    assert r_overlap.stopped_at_stage == "disjointness_check"

    r_wrong_ds = run_two_speed_validation_funnel(
        diagnostic_slice_tasks=["a"],
        held_out_tasks=["b"],
        holdout_fraction=0,
        diagnostic_runner=lambda _: [_trial("other_ds/a")],
        held_out_runner=lambda _: [_trial("b")],
    )
    assert r_wrong_ds.promoted is False
    assert r_wrong_ds.stopped_at_stage == "diagnostic_slice"


# B5. [P2] #176: Dependent patch conflict preserves regressed packet P as active rollback target
def test_r2_b5_dependent_patch_conflict_preserves_regressed_packet_p(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
    (repo / "harness").mkdir()
    (repo / "harness" / "x.py").write_text("x = 1\n")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    # Apply P: x=1 -> x=2
    (repo / "harness" / "x.py").write_text("x = 2\n")
    diff_p = repo / "trials/diffs/codex_packet_P/git.diff"
    diff_p.parent.mkdir(parents=True, exist_ok=True)
    diff_p.write_text(
        subprocess.run(["git", "diff", "HEAD"], cwd=repo, check=True, capture_output=True, text=True).stdout
    )
    # Apply dependent Q on same line: x=2 -> x=3
    (repo / "harness" / "x.py").write_text("x = 3\n")
    diff_q = repo / "trials/diffs/codex_packet_Q/git.diff"
    diff_q.parent.mkdir(parents=True, exist_ok=True)
    diff_q.write_text(
        "diff --git a/harness/x.py b/harness/x.py\n"
        "--- a/harness/x.py\n+++ b/harness/x.py\n@@ -1 +1 @@\n-x = 2\n+x = 3\n"
    )

    memory = FileSystemMemory(base_path=str(tmp_path / "trials"))
    engine = CodexUpdateEngine(repo_root=repo)
    for dp in (diff_p, diff_q):
        engine._accepted_run_stack.append(
            SimpleNamespace(diff_path=str(dp), packet_path="", events_path="", summary_path="", rolled_back=False, rollback_attempted=False)
        )
    loop = HLLoop(memory=memory, goal_store=GoalStore(tmp_path / "goal.json"))
    loop.system.set_update_engine(engine)

    state = run_campaign._new_campaign_state("camp", ["t1"])
    state["last_accepted_codex_update"] = {
        "packet_id": "codex_packet_P",
        "summary_id": "camp__summary_001",
        "trial_ids": ["t1__1"],
        "patches_applied": ["codex_update:accepted"],
        "diff_path": str(diff_p),
    }
    frontier = update_frontier({}, trials=[_trial("t1", score=1.0)], campaign_id="camp", model_scope="m", summary_id="camp__summary_001")
    frontier = update_frontier(
        frontier,
        trials=[_trial("t1", score=0.0, status=TrialStatus.FAILED, verified=True)],
        campaign_id="camp",
        model_scope="m",
        summary_id="camp__summary_002",
        active_packet_id="codex_packet_P",
    )
    summary_q = TrialSummary(
        summary_id="camp__summary_002",
        trial_ids=["t1__2"],
        patches_applied=["codex_update:accepted"],
    )

    event = run_campaign._frontier_regression_gate(
        loop=loop,
        memory=memory,
        campaign_state=state,
        memory_path=tmp_path / "trials",
        campaign_id="camp",
        summary=summary_q,
        frontier=frontier,
        packet_id="codex_packet_P",
    )
    assert event["rollback_applied"] is False
    assert event["rollback_conflict"] is True
    # Subsequent summary recording must NOT overwrite last_accepted_codex_update from P to Q
    run_campaign._record_campaign_summary(state, summary_q, codex_update_diff_path=str(diff_q))
    assert state["last_accepted_codex_update"]["packet_id"] == "codex_packet_P"
    assert state["rollback_conflicts"][0]["target_packet_id"] == "codex_packet_P"


# B6. [P3] #180/#199: Partial missing receipt in multi-receipt check fails closed
def test_r2_b6_missing_receipt_in_multi_receipt_check_fails_closed(tmp_path):
    memory = FileSystemMemory(base_path=str(tmp_path / "trials"))
    scope = model_scope_from_config({"provider": "openai", "model": "gpt-5.4"})
    valid_receipt = tmp_path / "post.receipt.json"
    valid_receipt.write_text(
        json.dumps(
            {
                "lane": "full",
                "returncode": 0,
                "model_scope": scope,
                "matched_snapshots": 2,
                "snapshots_verified": True,
                "no_comparable_snapshots": False,
                "project_tests_ran": True,
                "project_tests_passed": True,
            }
        )
    )
    missing_receipt = tmp_path / "holdout_missing.receipt.json"
    res = run_campaign.RegressionRunResult(returncode=0, failed_tasks=[], stdout="")
    assert (
        run_campaign._regression_verified_full_evidence(
            [res, res],
            receipt_paths=[valid_receipt, missing_receipt],
            lane="full",
            memory=memory,
            model_scope=scope,
        )
        is False
    )
