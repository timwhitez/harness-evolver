"""Regression tests for all 15 defects found in Independent Review Round 1."""

from __future__ import annotations

import json
import subprocess
from argparse import Namespace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench._harbor_adapter_issue16_base import sanitize_worker_previous_errors
from bench.agent import HLAgent
from bench.harbor import HarborRunner
from harness.tools.todo import TodoStore
from hl.frontier import (
    evaluate_candidate_promotion,
    evaluate_change_manifest,
    frontier_aggregate,
    update_frontier,
)
from hl.goals import GoalStore
from hl.guard_hits import analysis_summary_paths
from hl.loop import HLLoop, run_two_speed_validation_funnel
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
from meta.codex_update import CodexUpdateEngine
from scripts import run_campaign, submit_once
from tests.infra_fixtures import finalized_infra_metadata
from tests.test_harbor_attempt_aggregation import _attempt, _write_job, _write_per_trial_results
from tests.test_models_and_worker_policy import _tool_call, _tool_call_response
from tests.test_submit_evidence import write_job as write_submit_job


def _trial(
    task_id: str,
    *,
    trial_id: str | None = None,
    status: TrialStatus = TrialStatus.PASSED,
    score: float = 1.0,
    verified: bool = True,
    model_used: str = "deepseek-v4-flash",
    metadata: dict | None = None,
    token_usage: dict | None = None,
    error_log: list[str] | None = None,
    verifier_output: str = "",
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
        token_usage=dict(token_usage or {"input": 100, "cache": 0, "output": 50}),
        metadata=dict(metadata or {}),
        error_log=list(error_log or []),
        verifier_output=verifier_output,
        timestamp=datetime(2025, 1, 1, tzinfo=timezone.utc),
    )


# 1. [P1] #194: Hidden verifier logs, /tests/, /solution/, semicolon verifier_failure, qualified task_id
def test_r1_194_sanitize_blocks_verifier_paths_semicolon_tail_and_raw_logs():
    # Semicolon-containing verifier_failure payload must not leak tail
    lesson = (
        "Historical analysis lesson from sum_1 for fix-git: "
        "failure_category=assertion; "
        "verifier_failure=assert secret_token == 42; assert hidden_oracle_val == 99; "
        "agent_contribution=edited wrong file; reusable_mechanism=check git status"
    )
    out = sanitize_worker_previous_errors([lesson], task_id="fix-git")
    assert len(out) == 1
    assert "secret_token" not in out[0]
    assert "hidden_oracle_val" not in out[0]
    assert "agent_contribution=edited wrong file" in out[0]
    assert "reusable_mechanism=check git status" in out[0]

    # /tests/ and /solution/ after whitespace must be dropped
    leaked = sanitize_worker_previous_errors(
        [
            "failed in /tests/check.py assertion 42",
            "see /solution/solve.sh for answer",
            "## test-stdout.txt\nFAILED test_secret.py::test_answer - AssertionError: assert 0 == 999",
            '{ "reward": 0.0 }',
        ],
        task_id="fix-git",
    )
    assert leaked == []

    # Qualified task_id vs bare environment_name or "unknown" preserves same-task lessons
    qualified = (
        "Historical analysis lesson from sum_1 for terminal-bench/fix-git: "
        "failure_category=wrong_branch; agent_contribution=detached head"
    )
    assert len(sanitize_worker_previous_errors([qualified], task_id="fix-git")) == 1
    assert len(sanitize_worker_previous_errors([qualified], task_id="unknown")) == 1
    assert sanitize_worker_previous_errors([qualified], task_id="other-task") == []


def test_r1_194_hlloop_strips_raw_harbor_verifier_logs_before_worker_context(tmp_path):
    memory = FileSystemMemory(base_path=str(tmp_path / "trials"))
    memory.record_trial(
        _trial(
            "task-a",
            trial_id="task-a__1",
            status=TrialStatus.FAILED,
            score=0.0,
            verified=True,
            verifier_output='{ "reward": 0.0 }',
            metadata={"verifier_logs": "## test-stdout.txt\nFAILED test_secret.py::test_x"},
            error_log=[
                '{ "reward": 0.0 }',
                "## test-stdout.txt\nFAILED test_secret.py::test_x",
                "tool command exited with non-zero status",
            ],
        )
    )
    captured = []

    class CaptureRunner:
        def run(self, instruction, ctx):
            captured.append(dict(ctx))
            return _trial("task-a", trial_id="task-a__2")

    loop = HLLoop(memory=memory, goal_store=GoalStore(tmp_path / "goal.json"))
    loop.run_iteration(
        tasks=["task-a"],
        task_instructions={"task-a": "solve"},
        task_contexts={"task-a": {}},
        agent_runner=CaptureRunner(),
    )
    prev = captured[0].get("previous_errors") or []
    assert all("test_secret" not in item and "reward" not in item for item in prev)
    assert "tool command exited with non-zero status" in prev


# 2. [P1] #179: Real Harbor-split prefixed models must NOT falsely trigger model_identity_conflict
@pytest.mark.parametrize(
    ("agent_config", "obs_provider", "obs_name"),
    [
        ({"provider": "openai", "model": "openai/responses/gpt-5.5"}, "openai", "responses/gpt-5.5"),
        ({"provider": "azure", "model": "azure/responses/my-deploy"}, "azure", "responses/my-deploy"),
        (
            {"provider": "openrouter", "model": "openrouter/anthropic/claude-3.7-sonnet"},
            "openrouter",
            "anthropic/claude-3.7-sonnet",
        ),
        (
            {"provider": "openai_compatible", "model": "deepseek/deepseek-chat"},
            "deepseek",
            "deepseek-chat",
        ),
    ],
)
def test_r1_179_harbor_split_prefixed_models_pass_without_false_conflict(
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
    result = HarborRunner().parse_job_dir(
        job_dir,
        task_id="example-task",
        agent_config=agent_config,
    )
    assert result.status == TrialStatus.PASSED
    assert result.verified is True
    assert result.score == 1.0
    assert result.metadata["model_identity_conflict"] is False


# 3. [P2] #177: Baseline quarantine (source_summary_id="") must invalidate, not restore previous stable
def test_r1_177_baseline_quarantine_invalidates_promoted_snapshot(tmp_path):
    memory = FileSystemMemory(base_path=str(tmp_path / "trials"))
    scope = model_scope_from_config({"provider": "openai", "model": "gpt-5.4"})
    memory.save_regression(
        "task-a",
        RegressionSnapshot(
            task_id="task-a",
            harness_version="0.1.0",
            source_trial_id="t1",
            source_summary_id="sum1",
            model_scope=scope,
            validation_status="stable",
        ),
    )
    # Stage and promote t2 (creates previous_stable_snapshot=t1)
    snap = memory.get_regression_snapshot("task-a", model_scope=scope)
    snap.pending_candidate = RegressionSnapshot(
        task_id="task-a",
        harness_version="0.1.1",
        source_trial_id="t2",
        source_summary_id="sum2",
        model_scope=scope,
        validation_status="pending",
    ).model_dump(mode="json")
    memory.save_regression("task-a", snap)
    assert memory.mark_regression_stable("task-a", source_summary_id="sum2", model_scope=scope)
    memory.record_regression_run(
        "task-a",
        _trial(
            "task-a",
            trial_id="t3",
            status=TrialStatus.FAILED,
            score=0.0,
            verified=True,
            metadata={"model_config": {"provider": "openai", "model": "gpt-5.4"}},
        ),
        model_scope=scope,
    )

    state = run_campaign._new_campaign_state("camp", ["task-a"])
    quarantined = run_campaign._quarantine_known_failed_baseline_snapshots(
        memory,
        state,
        tmp_path / "trials",
        "camp",
        model_scope=scope,
        reason="flaky baseline",
    )
    assert quarantined == ["task-a"]
    after = memory.get_regression_snapshot("task-a", model_scope=scope)
    assert after.validation_status == "invalidated"


# 4. [P2] #195: Duplicate single-attempt trial_results must not bypass _incomplete_job_reasons
def test_r1_195_duplicate_single_attempt_triggers_incomplete_job(tmp_path):
    job_dir = tmp_path / "job"
    att = _attempt("example-task__1", 1.0, input_tokens=10, output_tokens=5, cost_usd=0.01)
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "result.json").write_text(
        json.dumps(
            {
                "n_total_trials": 2,
                "finished_at": "2026-09-05T00:00:00Z",
                "stats": {"n_completed_trials": 2, "n_running_trials": 0, "n_pending_trials": 0},
                "trial_results": [att, att],
            }
        )
    )
    result = HarborRunner().parse_job_dir(
        job_dir,
        task_id="example-task",
        agent_config={"n_attempts": 2},
    )
    assert result.verified is False
    assert result.status != TrialStatus.PASSED
    assert result.metadata["job_incomplete"] is True
    assert result.metadata["attempts_observed_for_task"] == 1


# 5. [P2] #178 & #196: _parse_result validates reward.txt and single-subdir recovery recovers token_usage
@pytest.mark.parametrize("raw_reward", ["2", "inf", "nan", "bad", "-0.1"])
def test_r1_178_legacy_parse_result_rejects_invalid_reward_txt(tmp_path, raw_reward):
    runner = HarborRunner(output_dir=tmp_path / "runs")
    reward_file = tmp_path / "runs" / "trial_1" / "verifier" / "reward.txt"
    reward_file.parent.mkdir(parents=True, exist_ok=True)
    reward_file.write_text(raw_reward)
    res = runner._parse_result("trial_1", "task-a", 0, "", "", 1.0)
    assert res.verified is False
    assert res.status == TrialStatus.ERROR
    assert res.score == 0.0
    assert res.metadata["invalid_verifier_reward"] is True


def test_r1_196_single_attempt_subdir_recovery_populates_token_usage(tmp_path):
    job_dir = tmp_path / "job"
    att = _attempt("example-task__1", 1.0, input_tokens=10, output_tokens=5, cost_usd=0.01)
    att["agent_result"]["n_cache_tokens"] = 8
    att["agent_result"]["metadata"] = {
        "token_usage_observation": {
            "schema": "worker_usage_v1_exclusive_input",
            "status": "complete",
            "unknown_fields": [],
        }
    }
    _write_per_trial_results(job_dir, [att])
    (job_dir / "result.json").unlink()

    res = HarborRunner().parse_job_dir(job_dir, task_id="example-task")
    assert res.token_usage.get("input") == 10
    assert res.token_usage.get("cache") == 8
    assert res.token_usage.get("output") == 5
    assert res.metadata["token_usage_observation"]["status"] == "complete"


# 6. [P2] #183: Replacing agent.todo_store before first agent.run() syncs todo_read/todo_write
def test_r1_183_replacing_todo_store_before_first_run_blocks_done(monkeypatch):
    calls = []

    def fake_completion(**_):
        calls.append(1)
        if len(calls) == 1:
            return _tool_call_response([_tool_call("c1", "todo_read", {})])
        if len(calls) == 2:
            return _tool_call_response([_tool_call("c2", "done", {"summary": "early"})])
        if len(calls) == 3:
            return _tool_call_response(
                [
                    _tool_call(
                        "c3",
                        "todo_write",
                        {"items": [{"id": "t1", "content": "finish work", "status": "completed"}]},
                    )
                ]
            )
        return _tool_call_response([_tool_call("c4", "done", {"summary": "finished"})])

    monkeypatch.setattr("bench.agent.litellm.completion", fake_completion)
    agent = HLAgent()
    agent.max_turns = 4
    pre_store = TodoStore()
    pre_store.replace([{"id": "t1", "content": "finish work", "status": "pending"}])
    agent.todo_store = pre_store

    agent.run("complete task", {"task_id": "task-pre"})
    assert agent.tool_registry.get("todo_read").store is pre_store
    assert agent.tool_registry.get("todo_write").store is pre_store
    assert len(calls) >= 3


# 7. [P2] #188: _run_campaign_two_speed_validation resolves paired baselines and fails fast if absent
def test_r1_188_two_speed_validation_resolves_baselines_and_short_circuits_without_them(tmp_path):
    memory = FileSystemMemory(base_path=str(tmp_path / "trials"))
    scope_cfg = {"provider": "openai", "model": "gpt-5.4"}
    scope = model_scope_from_config(scope_cfg)
    loop = HLLoop(memory=memory, goal_store=GoalStore(tmp_path / "goal.json"))
    all_tasks = [f"t{i}" for i in range(10)]
    state = run_campaign._new_campaign_state("camp", all_tasks)
    summary = TrialSummary(summary_id="camp__summary_001", total_tasks=len(all_tasks))

    # Without baselines and require_efficiency=True: fails BEFORE calling runner
    runner_calls = []

    class SpyRunner:
        def run(self, instruction, ctx):
            runner_calls.append(ctx["task_id"])
            return _trial(ctx["task_id"])

    outcome_missing = run_campaign._run_campaign_two_speed_validation(
        loop=loop,
        memory=memory,
        campaign_state=state,
        memory_path=tmp_path / "trials",
        campaign_id="camp",
        summary=summary,
        all_task_ids=all_tasks,
        agent_runner=SpyRunner(),
        model_scope=scope,
        require_efficiency=True,
        holdout_fraction=0.3,
        holdout_seed=0,
    )
    assert outcome_missing["promoted"] is False
    assert runner_calls == []

    # With pre-populated baselines (cost 1000) and cheaper candidates (cost 500): promotes!
    usage_obs = {
        "schema": "worker_usage_v1_exclusive_input",
        "status": "complete",
        "unknown_fields": [],
    }
    for tid in all_tasks:
        memory.record_trial(
            _trial(
                tid,
                trial_id=f"{tid}__base",
                model_used="gpt-5.4",
                token_usage={"input": 1000, "cache": 0, "output": 200},
                metadata={"model_config": scope_cfg, "token_usage_observation": usage_obs},
            )
        )

    class CheaperRunner:
        def run(self, instruction, ctx):
            return _trial(
                ctx["task_id"],
                trial_id=f"{ctx['task_id']}__cand",
                model_used="gpt-5.4",
                token_usage={"input": 400, "cache": 0, "output": 100},
                metadata={"model_config": scope_cfg, "token_usage_observation": usage_obs},
            )

    outcome_ok = run_campaign._run_campaign_two_speed_validation(
        loop=loop,
        memory=memory,
        campaign_state=state,
        memory_path=tmp_path / "trials",
        campaign_id="camp",
        summary=summary,
        all_task_ids=all_tasks,
        agent_runner=CheaperRunner(),
        model_scope=scope,
        require_efficiency=True,
        holdout_fraction=0.3,
        holdout_seed=0,
    )
    assert outcome_ok["promoted"] is True, outcome_ok
    assert outcome_ok["diagnostic_decision"]["promoted"] is True
    assert outcome_ok["held_out_decision"]["promoted"] is True


# 8. [P2] #191: guard_hits analysis_summary_paths finds campaign-scoped summary dirs in order
def test_r1_191_guard_hits_finds_campaign_scoped_and_run_suffixed_summaries(tmp_path):
    root = tmp_path / "analysis"
    for name in ("camp-a__summary_002", "camp-a__summary_001", "camp-a__summary_003__deadbeef"):
        p = root / "camp-a" / name / "summary.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}")

    found_camp = analysis_summary_paths(root, campaign_id="camp-a")
    assert [p.parent.name for p in found_camp] == [
        "camp-a__summary_001",
        "camp-a__summary_002",
        "camp-a__summary_003__deadbeef",
    ]
    found_all = analysis_summary_paths(root)
    assert len(found_all) == 3


# 9. [P2] #190: Infra-only frontier tasks excluded from denominator & baseline; verified ERROR score=1.0 rejected
def test_r1_190_infra_only_frontier_and_verified_error_score_one():
    f1 = update_frontier(
        {},
        trials=[
            _trial("ok-task", score=1.0, verified=True, status=TrialStatus.PASSED),
            _trial(
                "infra-only",
                score=0.0,
                verified=False,
                status=TrialStatus.ERROR,
                metadata=finalized_infra_metadata(),
            ),
        ],
        campaign_id="c",
        model_scope="m",
        summary_id="s1",
    )
    assert f1["aggregate"]["tasks"] == 1
    assert f1["aggregate"]["solved_tasks"] == 1
    assert f1["aggregate"]["frontier_score"] == 1.0
    assert f1["aggregate"]["infra_only_tasks"] == 1

    ev = evaluate_change_manifest(
        manifest={"packet_id": "p1", "expected_benefited_classes": []},
        trials=[_trial("infra-only", score=1.0, verified=True, status=TrialStatus.PASSED)],
        frontier_before=f1,
        summary_id="s2",
    )
    assert ev["flipped_pass"] == []
    assert ev["baseline_unavailable_pass"] == ["infra-only"]

    f2 = update_frontier(
        {},
        trials=[_trial("err-one", score=1.0, verified=True, status=TrialStatus.ERROR)],
        campaign_id="c",
        model_scope="m",
        summary_id="s2",
    )
    assert f2["tasks"]["err-one"]["passes"] == 0
    assert f2["tasks"]["err-one"]["best_score"] < 1.0
    assert f2["aggregate"]["solved_tasks"] == 0


# 10. [P2] #199: Empty worktree fingerprint rejected; receipt requires model_scope & project_tests_passed
def test_r1_199_rejects_empty_fingerprint_and_incomplete_receipt(tmp_path):
    memory = FileSystemMemory(base_path=str(tmp_path / "trials"))
    scope = model_scope_from_config({"provider": "openai", "model": "gpt-5.4"})
    res = run_campaign.RegressionRunResult(returncode=0, failed_tasks=[], stdout="")

    # Missing model_scope or project_tests_passed=False or bool matched_snapshots must fail
    for bad_payload in (
        {
            "lane": "full",
            "returncode": 0,
            "model_scope": "",
            "matched_snapshots": 1,
            "snapshots_verified": True,
            "project_tests_ran": True,
            "project_tests_passed": True,
        },
        {
            "lane": "full",
            "returncode": 0,
            "model_scope": scope,
            "matched_snapshots": 1,
            "snapshots_verified": True,
            "project_tests_ran": False,
            "project_tests_passed": False,
        },
        {
            "lane": "full",
            "returncode": 0,
            "model_scope": scope,
            "matched_snapshots": True,
            "snapshots_verified": True,
            "project_tests_ran": True,
            "project_tests_passed": True,
        },
    ):
        rp = tmp_path / "bad_receipt.json"
        rp.write_text(json.dumps(bad_payload))
        assert (
            run_campaign._regression_verified_full_evidence(
                [res],
                receipt_paths=[rp],
                lane="full",
                memory=memory,
                model_scope=scope,
            )
            is False
        )


# 11. [P2] #185: Two-speed receipt validation checks metadata.harbor_task_id
def test_r1_185_two_speed_rejects_contradictory_harbor_task_id():
    r = run_two_speed_validation_funnel(
        diagnostic_slice_tasks=["a"],
        held_out_tasks=["b"],
        holdout_fraction=0,
        diagnostic_runner=lambda _: [_trial("a")],
        held_out_runner=lambda _: [
            _trial("b", metadata={"harbor_task_id": {"path": "/tasks/ds/a"}})
        ],
    )
    assert r.promoted is False
    assert r.stopped_at_stage == "held_out_harbor"


# 12. [P2] #187: Swapped/mixed partial-worker models across tasks must NOT promote
def test_r1_187_swapped_partial_worker_models_rejected():
    obs = {
        "schema": "worker_usage_v1_exclusive_input",
        "status": "complete",
        "unknown_fields": [],
    }
    base = [
        _trial("a", model_used="deepseek-v4-flash", token_usage={"input": 1000, "cache": 0, "output": 100}, metadata={"token_usage_observation": obs}),
        _trial("b", model_used="gpt-5.4", token_usage={"input": 1000, "cache": 0, "output": 100}, metadata={"token_usage_observation": obs}),
    ]
    cand = [
        _trial("a", model_used="gpt-5.4", token_usage={"input": 400, "cache": 0, "output": 50}, metadata={"token_usage_observation": obs}),
        _trial("b", model_used="deepseek-v4-flash", token_usage={"input": 400, "cache": 0, "output": 50}, metadata={"token_usage_observation": obs}),
    ]
    decision = evaluate_candidate_promotion(base, cand)
    assert decision.promoted is False
    assert any("worker_config" in r for r in decision.reasons)


# 13. [P3] #176: rollback_diff resolves relative diff_path against self.repo_root
def test_r1_176_rollback_diff_resolves_relative_to_repo_root(tmp_path):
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
    diff_rel = Path("trials/diffs/codex_packet_P/git.diff")
    (repo / diff_rel).parent.mkdir(parents=True, exist_ok=True)
    (repo / diff_rel).write_text(diff_text)

    engine = CodexUpdateEngine(repo_root=repo)
    assert engine.rollback_accepted(packet_id="codex_packet_P", diff_path=str(diff_rel)) is True
    assert (repo / "harness" / "x.py").read_text() == "x = 1\n"


# 14. [P3] #200: result_persisted reflects actual persistence on evidence_recheck_failed
def test_r1_200_result_persisted_true_on_evidence_recheck_failed(tmp_path, monkeypatch):
    job = write_submit_job(tmp_path / "job")
    cfg = SubmitConfig(
        enabled=True,
        trigger_score=0.0,
        min_tasks_evaluated=1,
        min_attempts_per_task=1,
        require_clean_git=False,
        require_no_uncommitted_harness_diff=False,
    )
    gate = SubmitGate(cfg, submissions_dir=tmp_path / "subs")
    monkeypatch.setattr(gate, "_harbor_auth_ok", lambda: True)

    orig_inspect = submit_once.__dict__  # unused; mutate job after first check
    calls = {"n": 0}
    from hl import submit as submit_mod

    real_inspect = submit_mod.inspect_job

    def mutating_inspect(path, *, require_atif):
        calls["n"] += 1
        if calls["n"] == 2:
            (path / "result.json").write_text("{}")
        return real_inspect(path, require_atif=require_atif)

    monkeypatch.setattr(submit_mod, "inspect_job", mutating_inspect)
    res = gate.submit_once(
        campaign_id="c-recheck",
        best_job_dir=job,
        score=1.0,
        tasks_evaluated=1,
        full_regression_passed=True,
        dry_run=False,
    )
    assert res.attempted is False
    assert res.result_persisted is True
    payload = submit_once._result_payload(res, Namespace(dry_run=False), cfg)
    assert payload["result_persisted"] is True
    assert submit_once._exit_code(res, dry_run=False) == 1
