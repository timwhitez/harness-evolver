"""Regression tests for all 3 defects fixed from Independent Review Round 6."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from bench.usage import USAGE_SCHEMA
from hl.loop import run_two_speed_validation_funnel
from hl.memory import FileSystemMemory
from hl.regression_split import is_holdout_task
from hl.types import (
    TaskDifficulty,
    TaskDomain,
    TrialResult,
    TrialStatus,
    TrialSummary,
)
import scripts.run_campaign as run_campaign
from tests.infra_fixtures import finalized_infra_metadata


def _trial(
    task_id: str,
    *,
    trial_id: str,
    status: TrialStatus = TrialStatus.PASSED,
    score: float = 1.0,
    verified: bool = True,
    metadata: dict[str, Any] | None = None,
) -> TrialResult:
    meta = {
        "model_config": {"provider": "openai", "model": "gpt-5.4"},
        "token_usage_observation": {
            "schema": USAGE_SCHEMA,
            "status": "complete",
            "unknown_fields": [],
        },
    }
    if metadata:
        meta.update(metadata)
    return TrialResult(
        trial_id=trial_id,
        task_id=task_id,
        task_domain=TaskDomain.SOFTWARE_ENGINEERING,
        task_difficulty=TaskDifficulty.MEDIUM,
        status=status,
        score=score,
        verified=verified,
        model_used="gpt-5.4",
        token_usage={"input": 100, "cache": 0, "output": 50},
        metadata=meta,
    )


# ---------------------------------------------------------------------------
# R6-B1 (#188/#190): Exclude infra-failed candidates from paired baseline lookup
# ---------------------------------------------------------------------------


def test_r6_b1_paired_baseline_skips_infra_excluded_candidate_tasks(
    tmp_path: Path,
) -> None:
    mem = FileSystemMemory(base_path=str(tmp_path / "trials"))
    base_a = _trial("a", trial_id="base-a", status=TrialStatus.PASSED, score=1.0, verified=True)
    base_b = _trial("b", trial_id="base-b", status=TrialStatus.PASSED, score=1.0, verified=True)
    mem.record_trial(base_a)
    mem.record_trial(base_b)

    cand_a = _trial("a", trial_id="cand-a", status=TrialStatus.FAILED, score=0.0, verified=True)
    cand_b = _trial(
        "b",
        trial_id="cand-b",
        status=TrialStatus.ERROR,
        score=0.0,
        verified=False,
        metadata=finalized_infra_metadata(),
    )

    from types import SimpleNamespace

    state = run_campaign._new_campaign_state("camp_r6", ["a", "b"])
    manifest_dir = tmp_path / "trials" / "diffs" / "codex_packet_001"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "packet_id": "codex_packet_001",
        "baseline_trial_ids": ["base-a", "base-b"],
    }
    import json

    (manifest_dir / "change_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    state["last_accepted_codex_update"] = {
        "packet_id": "codex_packet_001",
        "diff_path": str(manifest_dir / "patch.diff"),
        "change_manifest_path": str(manifest_dir / "change_manifest.json"),
        "trial_ids": ["base-a", "base-b"],
    }
    summary = TrialSummary(summary_id="camp_r6__summary_002", iteration=2)
    fake_loop = SimpleNamespace(system=SimpleNamespace(update_engine=None))

    ev = run_campaign._evaluate_pending_change_manifest(
        loop=fake_loop,
        memory=mem,
        campaign_state=state,
        memory_path=tmp_path / "trials",
        campaign_id="camp_r6",
        summary=summary,
        trials=[cand_a, cand_b],
        frontier_before={},
        update_policy={},
    )
    assert ev["efficiency_pairing_status"] == "paired_complete"
    assert ev["baseline_trial_ids"] == ["base-a"]
    assert ev["efficiency_promotion"]["classification"] == "rejected_quality_regression"
    assert ev["rollback_recommended"] is True

    # If all candidates are finalized infra failures, pairing must not report paired_complete
    baselines_all_infra, status_all_infra = run_campaign._resolve_paired_baseline_trials(
        mem,
        state,
        manifest,
        {},
        [cand_b],
    )
    assert baselines_all_infra == []
    assert status_all_infra == "no_scheduled_candidate_trials"


# ---------------------------------------------------------------------------
# R6-B2 (#185): Normalized disjointness & holdout contamination checks
# ---------------------------------------------------------------------------


def test_r6_b2_two_speed_rejects_unnormalized_overlap_and_holdout_bypass(
    tmp_path: Path,
) -> None:
    def _runner(tasks: list[str]) -> list[TrialResult]:
        return [_trial(t.lstrip("./").strip(), trial_id=f"cand_{i}") for i, t in enumerate(tasks)]

    # 1. ./a vs ds1/a (both directions) and padded " a " vs ds1/a must fail disjointness
    for diag, hold in [
        (["./a"], ["ds1/a"]),
        (["ds1/a"], ["./a"]),
        ([" a "], ["ds1/a"]),
    ]:
        res = run_two_speed_validation_funnel(
            diagnostic_slice_tasks=diag,
            held_out_tasks=hold,
            holdout_fraction=0.0,
            diagnostic_runner=_runner,
            held_out_runner=_runner,
        )
        assert res.promoted is False
        assert res.stopped_at_stage == "disjointness_check"
        assert any("diagnostic_slice_overlaps_holdout" in r for r in res.reasons)

    # Distinct qualified datasets (ds1/a vs ds2/a) remain allowed
    res_distinct = run_two_speed_validation_funnel(
        diagnostic_slice_tasks=["ds1/a"],
        held_out_tasks=["ds2/a"],
        holdout_fraction=0.0,
        diagnostic_runner=lambda ts: [_trial(t, trial_id=f"c_{t}") for t in ts],
        held_out_runner=lambda ts: [_trial(t, trial_id=f"h_{t}") for t in ts],
    )
    assert res_distinct.promoted is True

    # 2. ./task_1 holdout contamination bypass must be rejected
    holdout_task = next(
        f"task_{i}" for i in range(20) if is_holdout_task(f"task_{i}", fraction=0.5, seed=0)
    )
    held_in_task = next(
        f"task_{i}" for i in range(20) if not is_holdout_task(f"task_{i}", fraction=0.5, seed=0)
    )
    res_hold = run_two_speed_validation_funnel(
        diagnostic_slice_tasks=[f"./{holdout_task}"],
        held_out_tasks=[held_in_task],
        holdout_fraction=0.5,
        holdout_seed=0,
        diagnostic_runner=_runner,
        held_out_runner=_runner,
    )
    assert res_hold.promoted is False
    assert res_hold.stopped_at_stage == "disjointness_check"
    assert any("diagnostic_slice_contains_holdout_task" in r for r in res_hold.reasons)


# ---------------------------------------------------------------------------
# R6-B3 (#191): _codex_update_decision parses run-suffixed summary_id iteration
# ---------------------------------------------------------------------------


def test_r6_b3_codex_update_decision_parses_run_suffixed_summary_iteration() -> None:
    failed = _trial("a", trial_id="f1", status=TrialStatus.FAILED, score=0.0, verified=True)
    for sid, expected_iter in [
        ("camp__summary_001__a1b2c3d4", 1),
        ("camp__summary_003__12345678", 3),
        ("camp__summary_007__a1b2c3d4_2", 7),
    ]:
        state = run_campaign._new_campaign_state("camp", ["a"])
        decide = run_campaign._codex_update_decision(
            {"min_failures": 2},
            campaign_state=state,
        )
        summary = TrialSummary(summary_id=sid, total_tasks=1, failed_tasks=1)
        decide(summary=summary, failed_trials=[failed])
        events = state.get("codex_update_events") or []
        assert events[-1]["iteration"] == expected_iter
