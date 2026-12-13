"""Regression tests for issues #185, #186, #187, #188, #189, #190."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench.usage import USAGE_SCHEMA
from hl.frontier import (
    evaluate_candidate_promotion,
    evaluate_change_manifest,
    update_frontier,
)
from hl.loop import (
    HLLoop,
    audit_worker_request_preflight,
    run_two_speed_validation_funnel,
)
from hl.memory import FileSystemMemory
from hl.types import (
    PromotionClassification,
    TaskDifficulty,
    TaskDomain,
    TokenWeightSchedule,
    TrialResult,
    TrialStatus,
    TrialSummary,
)
from scripts.run_campaign import (
    _evaluate_pending_change_manifest,
    _new_campaign_state,
    _run_campaign_two_speed_validation,
)
from tests.infra_fixtures import finalized_infra_metadata


def _make_trial(
    task_id: str,
    *,
    trial_id: str = "",
    status: TrialStatus = TrialStatus.PASSED,
    score: float = 1.0,
    verified: bool = True,
    uncached_input: int = 1000,
    cached_input: int = 4000,
    output_tokens: int = 500,
    model: str = "deepseek-v4-flash",
    provider: str = "openai_compatible",
    split: str = "held_out_eval_v1",
    evaluator: dict[str, str] | None = None,
    tool_env: dict[str, str] | None = None,
    extra_metadata: dict[str, object] | None = None,
) -> TrialResult:
    metadata: dict[str, object] = {
        "model_config": {
            "provider": provider,
            "base_url": "https://api.example.com/v1",
            "model": model,
            "reasoning_effort": "high",
            "max_output_tokens": 8000,
        },
        "task_split": {"split": split, "dataset": "terminal-bench-2.0"},
        "evaluator": evaluator or {"verifier": "harbor", "harbor_version": "0.22.0"},
        "tool_env_interface": tool_env or {"sandbox": "docker", "harness_interface": "rust_worker_v1"},
        "token_usage_observation": {
            "schema": USAGE_SCHEMA,
            "status": "complete",
            "unknown_fields": [],
        },
    }
    if extra_metadata:
        metadata.update(extra_metadata)
    return TrialResult(
        trial_id=trial_id or f"{task_id}__{model}",
        task_id=task_id,
        task_domain=TaskDomain.SOFTWARE_ENGINEERING,
        task_difficulty=TaskDifficulty.HARD,
        status=status,
        score=score,
        verified=verified,
        verifier_output="reward 1.0" if status == TrialStatus.PASSED else "reward 0.0",
        model_used=model,
        token_usage={"input": uncached_input, "cache": cached_input, "output": output_tokens},
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# Issue #185: Two-speed funnel verifies actual receipt tasks & rejects reuse
# ---------------------------------------------------------------------------


def test_issue_185_two_speed_funnel_verifies_receipts_and_short_circuits_incomplete_slice() -> None:
    holdout_called = False

    def held_out_runner(tasks):
        nonlocal holdout_called
        holdout_called = True
        return [_make_trial("a")]

    # Incomplete diagnostic slice (returns only ["a"] for requested ["a", "b"])
    # must fail at diagnostic_slice and NEVER start held_out_runner.
    res_inc = run_two_speed_validation_funnel(
        diagnostic_slice_tasks=["a", "b"],
        held_out_tasks=["c", "d"],
        holdout_fraction=0,
        diagnostic_runner=lambda tasks: [_make_trial("a")],
        held_out_runner=held_out_runner,
    )
    assert res_inc.promoted is False
    assert res_inc.stopped_at_stage == "diagnostic_slice"
    assert res_inc.held_out_ran is False
    assert holdout_called is False
    assert any("missing_tasks:b" in r for r in res_inc.reasons)

    # Diagnostic complete, but held_out returns diagnostic task ["a"] instead of ["c", "d"].
    res_reuse = run_two_speed_validation_funnel(
        diagnostic_slice_tasks=["a", "b"],
        held_out_tasks=["c", "d"],
        holdout_fraction=0,
        diagnostic_runner=lambda tasks: [_make_trial(t) for t in tasks],
        held_out_runner=lambda tasks: [_make_trial("a"), _make_trial("c")],
    )
    assert res_reuse.promoted is False
    assert res_reuse.stopped_at_stage == "held_out_harbor"
    assert any("cross_stage_task_reuse:a" in r for r in res_reuse.reasons)
    assert any("missing_tasks:d" in r for r in res_reuse.reasons)

    # Duplicate task receipts also rejected.
    res_dup = run_two_speed_validation_funnel(
        diagnostic_slice_tasks=["a"],
        held_out_tasks=["c"],
        holdout_fraction=0,
        diagnostic_runner=lambda tasks: [_make_trial("a"), _make_trial("a")],
        held_out_runner=lambda tasks: [_make_trial("c")],
    )
    assert res_dup.promoted is False
    assert res_dup.held_out_ran is False
    assert any("duplicate_tasks:a" in r for r in res_dup.reasons)

    # Mismatched explicit baseline receipts rejected too.
    res_bad_base = run_two_speed_validation_funnel(
        diagnostic_slice_tasks=["a", "b"],
        held_out_tasks=["c"],
        holdout_fraction=0,
        diagnostic_runner=lambda tasks: [_make_trial(t) for t in tasks],
        held_out_runner=lambda tasks: [_make_trial(t) for t in tasks],
        diagnostic_baseline_trials=[_make_trial("a")],
    )
    assert res_bad_base.promoted is False
    assert res_bad_base.held_out_ran is False
    assert any("baseline_missing_tasks:b" in r for r in res_bad_base.reasons)


# ---------------------------------------------------------------------------
# Issue #186: Explicit require_efficiency_promotion fails closed without baseline
# ---------------------------------------------------------------------------


def test_issue_186_require_efficiency_without_baseline_returns_insufficient_evidence() -> None:
    # 1) Slice efficiency required, no diagnostic baseline -> fails at diagnostic_slice.
    r_slice = run_two_speed_validation_funnel(
        diagnostic_slice_tasks=["a"],
        held_out_tasks=["b"],
        holdout_fraction=0,
        diagnostic_runner=lambda tasks: [_make_trial(t) for t in tasks],
        held_out_runner=lambda tasks: [_make_trial(t) for t in tasks],
        require_efficiency_on_slice=True,
        require_efficiency_on_holdout=False,
    )
    assert r_slice.promoted is False
    assert r_slice.stopped_at_stage == "diagnostic_slice"
    assert r_slice.held_out_ran is False
    assert any("missing_baseline_for_efficiency_promotion" in r for r in r_slice.reasons)

    # 2) Only holdout efficiency required, no holdout baseline -> fails at held_out_harbor.
    r_holdout = run_two_speed_validation_funnel(
        diagnostic_slice_tasks=["a"],
        held_out_tasks=["b"],
        holdout_fraction=0,
        diagnostic_runner=lambda tasks: [_make_trial(t) for t in tasks],
        held_out_runner=lambda tasks: [_make_trial(t) for t in tasks],
        require_efficiency_on_slice=False,
        require_efficiency_on_holdout=True,
    )
    assert r_holdout.promoted is False
    assert r_holdout.stopped_at_stage == "held_out_harbor"
    assert any("missing_baseline_for_efficiency_promotion" in r for r in r_holdout.reasons)

    # 3) Quality-only mode (neither requires efficiency) still succeeds without baseline.
    r_qual = run_two_speed_validation_funnel(
        diagnostic_slice_tasks=["a"],
        held_out_tasks=["b"],
        holdout_fraction=0,
        diagnostic_runner=lambda tasks: [_make_trial(t) for t in tasks],
        held_out_runner=lambda tasks: [_make_trial(t) for t in tasks],
        require_efficiency_on_slice=False,
        require_efficiency_on_holdout=False,
    )
    assert r_qual.promoted is True
    assert r_qual.stopped_at_stage == "completed"


# ---------------------------------------------------------------------------
# Issue #187: Efficiency promotion checks comparability across all dimensions
# ---------------------------------------------------------------------------


def test_issue_187_candidate_promotion_rejects_model_split_evaluator_and_env_conflicts() -> None:
    weights = TokenWeightSchedule(alpha_u=1.0, alpha_c=0.1, alpha_o=4.0)
    base = _make_trial("a", uncached_input=1000)

    # Control: identical comparability conditions, lower cost -> promoted.
    same_cand = _make_trial("a", uncached_input=500)
    ok = evaluate_candidate_promotion([base], [same_cand], token_weights=weights)
    assert ok.promoted is True
    assert ok.classification == PromotionClassification.PROMOTED_EFFICIENCY

    # Different model -> rejected with incomparable_worker_config.
    diff_model = _make_trial("a", model="gpt-5.4", uncached_input=500)
    dec_model = evaluate_candidate_promotion([base], [diff_model], token_weights=weights)
    assert dec_model.promoted is False
    assert dec_model.classification == PromotionClassification.INSUFFICIENT_EVIDENCE
    assert any("worker_config" in r for r in dec_model.reasons)

    # Different split -> rejected with incomparable_task_split.
    diff_split = _make_trial("a", split="other", uncached_input=500)
    dec_split = evaluate_candidate_promotion([base], [diff_split], token_weights=weights)
    assert dec_split.promoted is False
    assert dec_split.classification == PromotionClassification.INSUFFICIENT_EVIDENCE
    assert any("task_split" in r for r in dec_split.reasons)

    # Different evaluator -> rejected with incomparable_evaluator.
    diff_eval = _make_trial(
        "a",
        evaluator={"verifier": "harbor", "harbor_version": "0.99.0"},
        uncached_input=500,
    )
    dec_eval = evaluate_candidate_promotion([base], [diff_eval], token_weights=weights)
    assert dec_eval.promoted is False
    assert any("evaluator" in r for r in dec_eval.reasons)

    # Different tool_env_interface -> rejected with incomparable_tool_env_interface.
    diff_env = _make_trial(
        "a",
        tool_env={"sandbox": "podman", "harness_interface": "rust_worker_v2"},
        uncached_input=500,
    )
    dec_env = evaluate_candidate_promotion([base], [diff_env], token_weights=weights)
    assert dec_env.promoted is False
    assert any("tool_env_interface" in r for r in dec_env.reasons)


# ---------------------------------------------------------------------------
# Issue #188: Campaign wires efficiency promotion & two-speed validation funnel
# ---------------------------------------------------------------------------


def test_issue_188_campaign_manifest_eval_and_two_speed_funnel_integration(
    tmp_path: Path,
) -> None:
    memory_path = tmp_path / "trials"
    memory = FileSystemMemory(base_path=str(memory_path))
    base_a = _make_trial("a", trial_id="base-a", status=TrialStatus.PASSED, score=1.0)
    base_b = _make_trial("b", trial_id="base-b", status=TrialStatus.PASSED, score=1.0)
    memory.record_trial(base_a)
    memory.record_trial(base_b)

    cand_a = _make_trial("a", trial_id="cand-a", status=TrialStatus.PASSED, score=1.0)
    cand_b = _make_trial("b", trial_id="cand-b", status=TrialStatus.FAILED, score=0.0)
    memory.record_trial(cand_a)
    memory.record_trial(cand_b)

    run_dir = memory_path / "diffs" / "codex_packet_188"
    run_dir.mkdir(parents=True)
    diff_path = run_dir / "git.diff"
    diff_path.write_text("diff\n", encoding="utf-8")
    (run_dir / "change_manifest.json").write_text(
        json.dumps(
            {
                "accepted": True,
                "packet_id": "codex_packet_188",
                "prediction": {},
            }
        ),
        encoding="utf-8",
    )

    state = _new_campaign_state("camp-188", ["a", "b"])
    state["last_accepted_codex_update"] = {
        "packet_id": "codex_packet_188",
        "summary_id": "summary_001",
        "trial_ids": ["base-a", "base-b"],
        "patches_applied": ["codex_update:accepted"],
        "overall_score": 1.0,
        "diff_path": str(diff_path),
    }

    summary = TrialSummary(
        summary_id="summary_002",
        trial_ids=["cand-a", "cand-b"],
        total_tasks=2,
        passed=1,
        failed=1,
        overall_score=0.5,
    )
    loop = HLLoop(memory=memory)
    evaluation = _evaluate_pending_change_manifest(
        loop=loop,
        memory=memory,
        campaign_state=state,
        memory_path=memory_path,
        campaign_id="camp-188",
        summary=summary,
        trials=[cand_a, cand_b],
        frontier_before={},
        update_policy={"cooldown_after_rollback": 0},
    )

    assert "efficiency_promotion" in evaluation
    assert evaluation["efficiency_promotion"]["classification"] == "rejected_quality_regression"
    assert evaluation["rollback_recommended"] is True
    assert evaluation["efficiency_pairing_status"] == "paired_complete"

    # Rotated tasks without paired baseline report insufficient_evidence explicitly.
    state2 = _new_campaign_state("camp-188-rot", ["c", "d"])
    run_dir2 = memory_path / "diffs" / "codex_packet_188_rot"
    run_dir2.mkdir(parents=True)
    (run_dir2 / "change_manifest.json").write_text(
        json.dumps({"accepted": True, "packet_id": "codex_packet_188_rot", "prediction": {}}),
        encoding="utf-8",
    )
    state2["last_accepted_codex_update"] = {
        "packet_id": "codex_packet_188_rot",
        "summary_id": "summary_001",
        "trial_ids": ["base-a", "base-b"],
        "diff_path": str(run_dir2 / "git.diff"),
    }
    rot_c = _make_trial("c", trial_id="rot-c", status=TrialStatus.PASSED, score=1.0)
    eval_rot = _evaluate_pending_change_manifest(
        loop=loop,
        memory=memory,
        campaign_state=state2,
        memory_path=memory_path,
        campaign_id="camp-188-rot",
        summary=TrialSummary(summary_id="summary_002", trial_ids=["rot-c"], total_tasks=1, passed=1),
        trials=[rot_c],
        frontier_before={},
        update_policy={},
    )
    assert eval_rot["efficiency_promotion"]["classification"] == "insufficient_evidence"
    assert eval_rot["rollback_recommended"] is False

    # Campaign two-speed validation short-circuits before held_out when diagnostic fails.
    held_out_invoked = False

    def held_out_runner(tasks):
        nonlocal held_out_invoked
        held_out_invoked = True
        return [_make_trial(t) for t in tasks]

    ts_record = _run_campaign_two_speed_validation(
        loop=loop,
        memory=memory,
        campaign_state=state,
        memory_path=memory_path,
        campaign_id="camp-188",
        summary=summary,
        diagnostic_slice_tasks=["a"],
        held_out_tasks=["b"],
        holdout_fraction=0,
        diagnostic_runner=lambda tasks: [
            _make_trial("a", status=TrialStatus.FAILED, score=0.0)
        ],
        held_out_runner=held_out_runner,
    )
    assert ts_record["promoted"] is False
    assert ts_record["stopped_at_stage"] == "diagnostic_slice"
    assert ts_record["held_out_ran"] is False
    assert held_out_invoked is False
    assert len(state["two_speed_validations"]) == 1


# ---------------------------------------------------------------------------
# Issue #189: Preflight catches deleted or role-swapped initial task message
# ---------------------------------------------------------------------------


def test_issue_189_preflight_catches_deleted_or_role_swapped_initial_task() -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "done",
                "description": "Finish task",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    sys_msg = {"role": "system", "content": "sys rules"}
    task_msg = {"role": "user", "content": "original task"}

    # 1) Deleted initial task message -> rejected.
    r_deleted = audit_worker_request_preflight(
        turn_requests=[
            {"messages": [sys_msg, task_msg], "tools": tools},
            {"messages": [sys_msg], "tools": tools},
        ]
    )
    assert r_deleted.passed is False
    assert any("missing_initial_task_prefix" in r for r in r_deleted.reasons)

    # 2) Role swapped to assistant -> rejected.
    r_swapped = audit_worker_request_preflight(
        turn_requests=[
            {"messages": [sys_msg, task_msg], "tools": tools},
            {"messages": [sys_msg, {"role": "assistant", "content": "new"}], "tools": tools},
        ]
    )
    assert r_swapped.passed is False
    assert any("changed_initial_task_role" in r for r in r_swapped.reasons)

    # 3) Content modified -> rejected.
    r_modified = audit_worker_request_preflight(
        turn_requests=[
            {"messages": [sys_msg, task_msg], "tools": tools},
            {"messages": [sys_msg, {"role": "user", "content": "changed"}], "tools": tools},
        ]
    )
    assert r_modified.passed is False
    assert any("unstable_initial_task_prefix_bytes" in r for r in r_modified.reasons)

    # 4) Appending subsequent turns while preserving messages[0..1] -> passes.
    r_append = audit_worker_request_preflight(
        turn_requests=[
            {"messages": [sys_msg, task_msg], "tools": tools},
            {
                "messages": [
                    sys_msg,
                    task_msg,
                    {"role": "assistant", "content": "working"},
                    {"role": "user", "content": "continue"},
                ],
                "tools": tools,
            },
        ]
    )
    assert r_append.passed is True
    assert r_append.reasons == []


# ---------------------------------------------------------------------------
# Issue #190: Excluded infra failures & unverified scores in frontier/manifest
# ---------------------------------------------------------------------------


def test_issue_190_frontier_and_manifest_exclude_infra_and_reject_unverified_pass() -> None:
    pass_trial = _make_trial("a", status=TrialStatus.PASSED, score=1.0, verified=True)
    frontier = update_frontier(
        {},
        trials=[pass_trial],
        campaign_id="camp",
        model_scope="scope",
        summary_id="sum_1",
    )
    assert frontier["tasks"]["a"]["passes"] == 1
    assert frontier["tasks"]["a"]["best_score"] == 1.0

    # Finalized infra failure preserves raw history but does NOT add regression or fail count.
    infra_fail = _make_trial(
        "a",
        trial_id="a__infra",
        status=TrialStatus.ERROR,
        score=0.0,
        verified=False,
        extra_metadata=finalized_infra_metadata(),
    )
    frontier_after_infra = update_frontier(
        frontier,
        trials=[infra_fail],
        campaign_id="camp",
        model_scope="scope",
        summary_id="sum_2",
        active_packet_id="pkt_1",
    )
    assert frontier_after_infra["tasks"]["a"]["passes"] == 1
    assert frontier_after_infra["tasks"]["a"]["failures"] == 0
    assert frontier_after_infra["tasks"]["a"]["infra_failures"] == 1
    assert frontier_after_infra["tasks"]["a"]["regressed_after_packet"] == []
    assert any(
        h.get("infrastructure_excluded") is True
        for h in frontier_after_infra["tasks"]["a"]["history"]
    )

    # Manifest evaluation also ignores finalized infra failure as a regression miss.
    ev = evaluate_change_manifest(
        manifest={"packet_id": "pkt_1", "prediction": {"expected_fixed_task_classes": []}},
        trials=[infra_fail],
        frontier_before=frontier,
        summary_id="sum_2",
    )
    assert ev["flipped_fail"] == []
    assert ev["miss_count"] == 0
    assert ev["infra_excluded_tasks"] == ["a"]

    # Unverified score=1.0 cannot establish a solved baseline.
    unverified_high = _make_trial(
        "b",
        status=TrialStatus.ERROR,
        score=1.0,
        verified=False,
    )
    frontier_unv = update_frontier(
        {},
        trials=[unverified_high],
        campaign_id="camp",
        model_scope="scope",
        summary_id="sum_1",
    )
    assert frontier_unv["tasks"]["b"]["passes"] == 0
    assert frontier_unv["tasks"]["b"]["best_score"] < 1.0

    # Real Worker failure still triggers regressed_after_packet.
    real_fail = _make_trial("a", trial_id="a__real_fail", status=TrialStatus.FAILED, score=0.0, verified=True)
    frontier_real = update_frontier(
        frontier_after_infra,
        trials=[real_fail],
        campaign_id="camp",
        model_scope="scope",
        summary_id="sum_3",
        active_packet_id="pkt_2",
    )
    assert frontier_real["tasks"]["a"]["failures"] == 1
    assert frontier_real["tasks"]["a"]["regressed_after_packet"] == ["pkt_2"]
