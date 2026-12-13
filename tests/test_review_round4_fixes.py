"""Regression tests for all 5 defects fixed from Independent Review Round 4."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from bench._harbor_adapter_issue16_base import (
    _PREVIOUS_ERROR_LESSON_TASK_RE,
    sanitize_worker_previous_errors,
)
from bench.harbor import HarborRunner
from bench.usage import USAGE_SCHEMA
from hl.frontier import evaluate_candidate_promotion
from hl.loop import HLLoop
from hl.memory import FileSystemMemory
from hl.types import (
    TaskDifficulty,
    TaskDomain,
    TrialResult,
    TrialStatus,
    TrialSummary,
)
import scripts.run_campaign as run_campaign


def _trial(
    task_id: str,
    *,
    uncached: int = 1000,
    model: str = "gpt-5.4",
    meta: dict[str, Any] | None = None,
) -> TrialResult:
    m = dict(meta or {})
    m.setdefault(
        "token_usage_observation",
        {"schema": USAGE_SCHEMA, "status": "complete", "unknown_fields": []},
    )
    return TrialResult(
        trial_id=f"t_{task_id.replace('/', '_')}_{uncached}",
        task_id=task_id,
        task_domain=TaskDomain.SOFTWARE_ENGINEERING,
        task_difficulty=TaskDifficulty.MEDIUM,
        status=TrialStatus.PASSED,
        score=1.0,
        verified=True,
        model_used=model,
        token_usage={"input": uncached, "cache": 0, "output": 100},
        metadata=m,
    )


# ---------------------------------------------------------------------------
# R4-A1 (#194): :: qualified lesson task IDs
# ---------------------------------------------------------------------------


def test_r4_a1_lesson_regex_preserves_double_colon_task_ids() -> None:
    lesson = (
        "Historical analysis lesson from summary_001 for tb2::fix-git: "
        "failure_category=wrong_output; reusable_mechanism=check git status"
    )
    match = _PREVIOUS_ERROR_LESSON_TASK_RE.match(lesson)
    assert match is not None
    assert match.group(1) == "tb2::fix-git"

    assert sanitize_worker_previous_errors([lesson], task_id="tb2::fix-git") == [lesson]
    assert sanitize_worker_previous_errors([lesson], task_id="fix-git") == [lesson]
    assert sanitize_worker_previous_errors([lesson], task_id="tb2::other") == []
    assert sanitize_worker_previous_errors([lesson], task_id="tb2") == []


# ---------------------------------------------------------------------------
# R4-A2 (#178/#195): Multi-attempt incomplete jobs preserve ERROR status
# ---------------------------------------------------------------------------


def test_r4_a2_multi_attempt_incomplete_preserves_error_for_invalid_reward_and_exceptions(
    tmp_path: Path,
) -> None:
    runner = HarborRunner()

    # 1. Invalid reward + passing attempt in incomplete job (2 of 3)
    j0 = tmp_path / "j0"
    j0.mkdir()
    (j0 / "result.json").write_text(
        json.dumps(
            {
                "trial_results": [
                    {
                        "trial_name": "task-a__1",
                        "task_name": "task-a",
                        "verifier_result": {"rewards": {"reward": "bad"}},
                    },
                    {
                        "trial_name": "task-a__2",
                        "task_name": "task-a",
                        "verifier_result": {"rewards": {"reward": 1.0}},
                    },
                ],
                "n_total_trials": 3,
                "finished_at": "2026-01-01T00:00:00Z",
                "stats": {"n_completed_trials": 2},
            }
        ),
        encoding="utf-8",
    )
    r0 = runner.parse_job_dir(j0, task_id="task-a", agent_config={"n_attempts": 3})
    assert r0.status == TrialStatus.ERROR
    assert r0.verified is False
    assert r0.metadata.get("invalid_verifier_reward") is True
    assert r0.metadata.get("job_incomplete") is True

    # 2. Two RuntimeError attempts in incomplete job (2 of 3)
    j1 = tmp_path / "j1"
    j1.mkdir()
    (j1 / "result.json").write_text(
        json.dumps(
            {
                "trial_results": [
                    {
                        "trial_name": "task-a__1",
                        "task_name": "task-a",
                        "exception_info": {
                            "exception_type": "RuntimeError",
                            "exception_message": "boom 1",
                        },
                    },
                    {
                        "trial_name": "task-a__2",
                        "task_name": "task-a",
                        "exception_info": {
                            "exception_type": "RuntimeError",
                            "exception_message": "boom 2",
                        },
                    },
                ],
                "n_total_trials": 3,
                "finished_at": "2026-01-01T00:00:00Z",
                "stats": {"n_completed_trials": 2, "n_errored_trials": 2},
            }
        ),
        encoding="utf-8",
    )
    r1 = runner.parse_job_dir(j1, task_id="task-a", agent_config={"n_attempts": 3})
    assert r1.status == TrialStatus.ERROR
    assert r1.verified is False
    assert r1.metadata.get("job_incomplete") is True


# ---------------------------------------------------------------------------
# R4-B1 (#187): Per-task comparability when dataset_path=None & task_resolver=None
# ---------------------------------------------------------------------------


def test_r4_b1_per_task_comparability_runs_without_dataset_path() -> None:
    cfg = {"provider": "openai", "model": "gpt-5.4"}

    # Case A: harbor_task_id.path vs path task_id
    d1a = evaluate_candidate_promotion(
        [
            _trial("a", uncached=1000, meta={"model_config": cfg, "harbor_task_id": {"path": "/ds/a"}, "task_split": "holdout"}),
            _trial("b", uncached=1000, meta={"model_config": cfg, "harbor_task_id": {"path": "/ds/b"}}),
        ],
        [
            _trial("/ds/a", uncached=500, meta={"model_config": cfg}),
            _trial("/ds/b", uncached=500, meta={"model_config": cfg, "task_split": "holdout"}),
        ],
    )
    assert d1a.promoted is False
    assert any("incomparable_task_split:one_sided_missing" in r for r in d1a.reasons)

    # Case B: ./ds/a vs ds/a
    d1b = evaluate_candidate_promotion(
        [
            _trial("./ds/a", uncached=1000, meta={"model_config": cfg, "task_split": "holdout"}),
            _trial("./ds/b", uncached=1000, meta={"model_config": cfg}),
        ],
        [
            _trial("ds/a", uncached=500, meta={"model_config": cfg}),
            _trial("ds/b", uncached=500, meta={"model_config": cfg, "task_split": "holdout"}),
        ],
    )
    assert d1b.promoted is False
    assert any("incomparable_task_split:one_sided_missing" in r for r in d1b.reasons)


# ---------------------------------------------------------------------------
# R4-B2 (#187): Contradictory model_used vs metadata.model_used & partial model_config
# ---------------------------------------------------------------------------


def test_r4_b2_contradictory_model_used_and_partial_model_config_rejected() -> None:
    base = [
        _trial(
            "a",
            uncached=1000,
            model="deepseek-chat",
            meta={"model_config": {"provider": "deepseek", "model": "deepseek-chat"}},
        )
    ]

    # Case A: TrialResult.model_used contradicted by metadata["model_used"]
    d2a = evaluate_candidate_promotion(
        base,
        [
            _trial(
                "a",
                uncached=500,
                model="gpt-5.4",
                meta={
                    "model_used": "deepseek-chat",
                    "model_config": {"provider": "deepseek", "model": "deepseek-chat"},
                },
            )
        ],
    )
    assert d2a.promoted is False
    assert any("conflicting_worker_config" in r for r in d2a.reasons)

    # Case B: Mapping trial["model_used"] contradicted by metadata["model_used"]
    d2b = evaluate_candidate_promotion(
        base,
        [
            {
                "task_id": "a",
                "status": "passed",
                "score": 1.0,
                "verified": True,
                "model_used": "deepseek-chat",
                "token_usage": {"input": 500, "cache": 0, "output": 100},
                "metadata": {
                    "model_used": "gpt-5.4",
                    "model_config": {"provider": "deepseek", "model": "deepseek-chat"},
                    "token_usage_observation": {
                        "schema": USAGE_SCHEMA,
                        "status": "complete",
                        "unknown_fields": [],
                    },
                },
            }
        ],
    )
    assert d2b.promoted is False
    assert any("conflicting_worker_config" in r for r in d2b.reasons)

    # Case C: Partial model_config (missing provider) contradicted by trial.model_used
    d2c = evaluate_candidate_promotion(
        [_trial("a", uncached=1000, model="deepseek-chat", meta={"model_config": {"model": "deepseek-chat"}})],
        [_trial("a", uncached=500, model="gpt-5.4", meta={"model_config": {"model": "deepseek-chat"}})],
    )
    assert d2c.promoted is False
    assert any("conflicting_worker_config" in r for r in d2c.reasons)


# ---------------------------------------------------------------------------
# R4-B3 (#188): diagnostic_slice_size=0 and invalid values in _run_campaign_two_speed_validation
# ---------------------------------------------------------------------------


def test_r4_b3_campaign_two_speed_preserves_zero_slice_and_validates_negative(
    tmp_path: Path,
) -> None:
    mem = FileSystemMemory(base_path=str(tmp_path / "trials"))
    loop = HLLoop(memory=mem)
    state: dict[str, Any] = {}
    summary = TrialSummary(summary_id="sum_001", iteration=1)
    ran: list[str] = []

    rec_zero = run_campaign._run_campaign_two_speed_validation(
        loop=loop,
        memory=mem,
        campaign_state=state,
        memory_path=tmp_path / "trials",
        campaign_id="camp_zero",
        summary=summary,
        all_task_ids=["t0", "t1", "t2", "t3", "t4"],
        diagnostic_slice_size=0,
        holdout_fraction=0.2,
        holdout_seed=0,
        diagnostic_runner=lambda ts: (ran.extend(ts), [])[1],
        held_out_runner=lambda ts: (ran.extend(ts), [])[1],
    )
    assert rec_zero["promoted"] is False
    assert rec_zero["diagnostic_slice_tasks"] == []
    assert "empty_diagnostic_slice" in rec_zero["reasons"]
    assert ran == []

    with pytest.raises(ValueError):
        run_campaign._run_campaign_two_speed_validation(
            loop=loop,
            memory=mem,
            campaign_state=state,
            memory_path=tmp_path / "trials",
            campaign_id="camp_neg",
            summary=summary,
            all_task_ids=["t0", "t1", "t2"],
            diagnostic_slice_size=-1,
            require_efficiency=True,
        )
