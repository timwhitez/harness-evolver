"""Regression tests for all 12 defects fixed from Independent Review Round 3."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from bench._harbor_adapter_issue16_base import sanitize_worker_previous_errors
from bench.harbor import HarborRunner
from hl.evaluation_applicability import extract_trial_observation
from hl.frontier import evaluate_candidate_promotion
from hl.loop import HLLoop, run_two_speed_validation_funnel
from hl.memory import FileSystemMemory
from hl.types import (
    NonInferiorityGateConfig,
    TaskDifficulty,
    TaskDomain,
    TrialResult,
    TrialStatus,
    TrialSummary,
)
from meta.codex_update import CodexUpdateEngine
import scripts.run_campaign as run_campaign
from tests.infra_fixtures import finalized_infra_metadata


def _trial(
    task_id: str,
    *,
    trial_id: str,
    status: TrialStatus = TrialStatus.PASSED,
    score: float = 1.0,
    verified: bool = True,
    model_used: str = "gpt-5.4",
    harbor_job_dir: str = "",
    metadata: dict[str, Any] | None = None,
) -> TrialResult:
    meta = {
        "model_config": {
            "provider": "openai",
            "model": "gpt-5.4",
            "reasoning_effort": "medium",
        },
        "token_usage_observation": {
            "schema": "worker_usage_v1_exclusive_input",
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
        model_used=model_used,
        harbor_job_dir=harbor_job_dir,
        token_usage={"input": 100, "cache": 50, "output": 40},
        metadata=meta,
    )


# ---------------------------------------------------------------------------
# A1 (#179): OpenRouter upstream preservation, directional split, aggregate
# ---------------------------------------------------------------------------


def test_a1_openrouter_identity_directionality_and_canonical_aggregate(tmp_path: Path) -> None:
    runner = HarborRunner()

    def _raw_model_trial(provider: str, name: str) -> dict[str, Any]:
        return {"agent_info": {"model_info": {"provider": provider, "name": name}}}

    # 1. openai_compatible + openrouter/openai/gpt-5.4 matches Harbor openrouter + openai/gpt-5.4
    assert (
        runner._model_identity_conflict_reason(
            {"provider": "openai_compatible", "model": "openrouter/openai/gpt-5.4"},
            _raw_model_trial("openrouter", "openai/gpt-5.4"),
        )
        == ""
    )

    # 2. Direct openai + gpt-5.4 MUST conflict with recorded openrouter/openai/gpt-5.4
    conflict = runner._model_identity_conflict_reason(
        {"provider": "openai", "model": "gpt-5.4"},
        _raw_model_trial("openrouter", "openai/gpt-5.4"),
    )
    assert conflict != ""

    # 3. Configured openrouter + openai/gpt-5.4 accepts Harbor's split provider=openai, name=gpt-5.4
    assert (
        runner._model_identity_conflict_reason(
            {"provider": "openrouter", "model": "openai/gpt-5.4"},
            _raw_model_trial("openai", "gpt-5.4"),
        )
        == ""
    )

    # 4. Multi-attempt aggregation with canonical equivalent aliases (gpt-5.4 vs responses/gpt-5.4)
    # must NOT emit model_used="multiple" when no identity conflict exists.
    job_dir = tmp_path / "job_alias"
    job_dir.mkdir()
    for idx, model_name in enumerate(("gpt-5.4", "responses/gpt-5.4"), start=1):
        tdir = job_dir / f"task-a__att{idx}"
        tdir.mkdir()
        (tdir / "result.json").write_text(
            json.dumps(
                {
                    "id": f"att-{idx}",
                    "task_name": "task-a",
                    "config": {"task": {"path": str(tmp_path / "ds" / "task-a")}},
                    "agent_info": {
                        "name": "hl-worker",
                        "model_info": {"provider": "openai", "name": model_name},
                    },
                    "verifier_result": {"rewards": {"reward": 1.0}},
                }
            ),
            encoding="utf-8",
        )
    (job_dir / "result.json").write_text(
        json.dumps({"id": "job-alias", "n_total_trials": 2}),
        encoding="utf-8",
    )
    res = runner.parse_job_dir(
        job_dir,
        task_id="task-a",
        returncode=0,
        stdout="",
        stderr="",
        wall_time=1.0,
        agent_config={"provider": "openai", "model": "gpt-5.4", "n_attempts": 2},
    )
    assert res.metadata.get("model_identity_conflict") is not True
    assert res.model_used != "multiple"
    assert res.verified is True
    assert res.status == TrialStatus.PASSED


# ---------------------------------------------------------------------------
# A2 (#178/#179/#195/#196) & A5: Recovery dedup, incomplete check, ERROR status
# ---------------------------------------------------------------------------


def test_a2_recovery_deduplicates_duplicate_result_files_and_checks_incomplete(
    tmp_path: Path,
) -> None:
    runner = HarborRunner()
    job_dir = tmp_path / "job_recover"
    tdir = job_dir / "task-a__att1"
    dup_dir = job_dir / "task-a__att1_dup"
    tdir.mkdir(parents=True)
    dup_dir.mkdir(parents=True)
    payload = {
        "id": "same-attempt-id",
        "task_name": "task-a",
        "config": {"task": {"path": str(tmp_path / "ds" / "task-a")}},
        "agent_info": {
            "name": "hl-worker",
            "model_info": {"provider": "openai", "name": "gpt-5.5"},
        },
        "verifier_result": {"rewards": {"reward": 1.0}},
    }
    (tdir / "result.json").write_text(json.dumps(payload), encoding="utf-8")
    (dup_dir / "result.json").write_text(json.dumps(payload), encoding="utf-8")

    # No top-level job_dir/result.json -> goes through _parse_results_from_trials recovery path
    res = runner.parse_job_dir(
        job_dir,
        task_id="task-a",
        returncode=0,
        stdout="",
        stderr="",
        wall_time=2.0,
        agent_config={"provider": "openai", "model": "gpt-5.4", "n_attempts": 2},
    )
    assert res.metadata.get("duplicate_trial_results_deduplicated") == 1
    assert res.metadata.get("model_identity_conflict") is True
    assert res.metadata.get("job_incomplete") is True
    assert res.verified is False
    assert res.status == TrialStatus.ERROR


def test_a5_incomplete_job_preserves_error_status_in_single_attempt_and_recovery(
    tmp_path: Path,
) -> None:
    runner = HarborRunner()
    for with_top_level in (True, False):
        job_dir = tmp_path / f"job_err_{with_top_level}"
        tdir = job_dir / "task-a__att1"
        tdir.mkdir(parents=True)
        (tdir / "result.json").write_text(
            json.dumps(
                {
                    "id": "err-att-1",
                    "task_name": "task-a",
                    "config": {"task": {"path": str(tmp_path / "ds" / "task-a")}},
                    "agent_info": {
                        "name": "hl-worker",
                        "model_info": {"provider": "openai", "name": "gpt-5.4"},
                    },
                    "exception_info": {
                        "exception_type": "RuntimeError",
                        "exception_message": "container crashed",
                    },
                }
            ),
            encoding="utf-8",
        )
        if with_top_level:
            (job_dir / "result.json").write_text(
                json.dumps({"id": "job-err", "n_total_trials": 2}),
                encoding="utf-8",
            )
        res = runner.parse_job_dir(
            job_dir,
            task_id="task-a",
            returncode=1,
            stdout="",
            stderr="",
            wall_time=1.0,
            agent_config={"provider": "openai", "model": "gpt-5.4", "n_attempts": 2},
        )
        assert res.metadata.get("job_incomplete") is True
        assert res.verified is False
        assert res.status == TrialStatus.ERROR


# ---------------------------------------------------------------------------
# A3 (#194): Embedded markdown verifier headers without fixed extension allowlist
# ---------------------------------------------------------------------------


def test_a3_python_previous_error_sanitizes_embedded_markdown_headers() -> None:
    assert (
        sanitize_worker_previous_errors(
            [
                "Attempt 1 failed: ## check.log expected=42",
                "## stdout\nexpected secret value",
                "[attempt 2] ## output.xml <failure/>",
            ],
            task_id="task-a",
        )
        == []
    )
    cleaned = sanitize_worker_previous_errors(
        [
            "Historical analysis lesson from trial_1 for task-a: root_cause=wrong path; verifier_failure=## stdout leak; reusable_mechanism=use /app/out"
        ],
        task_id="task-a",
    )
    assert cleaned == [
        "Historical analysis lesson from trial_1 for task-a: root_cause=wrong path; reusable_mechanism=use /app/out"
    ]


# ---------------------------------------------------------------------------
# A4 (#176): CWD-relative diff_path matching when repo_root != cwd
# ---------------------------------------------------------------------------


def test_a4_normalized_diff_key_matches_existing_cwd_relative_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    cwd_dir = tmp_path / "caller_cwd"
    diff_dir = cwd_dir / "diffs"
    diff_dir.mkdir(parents=True)
    diff_file = diff_dir / "patch_001.diff"
    diff_file.write_text("diff --git a/x b/x\n", encoding="utf-8")

    monkeypatch.chdir(cwd_dir)
    engine = CodexUpdateEngine(repo_root=repo_root)
    assert engine._normalized_diff_key("diffs/patch_001.diff") == diff_file.resolve()
    assert engine._normalized_diff_key(str(diff_file.resolve())) == diff_file.resolve()


# ---------------------------------------------------------------------------
# B1 (#185/#188): Two-speed validation funnel with real Harbor harbor_task_id
# ---------------------------------------------------------------------------


def test_b1_two_speed_funnel_accepts_single_dataset_harbor_paths_and_rejects_cross_dataset(
    tmp_path: Path,
) -> None:
    ds_root = tmp_path / "tb_dataset"
    for name in ("task-a", "task-b"):
        tdir = ds_root / name
        tdir.mkdir(parents=True)
        (tdir / "task.toml").write_text(f'name = "{name}"\n', encoding="utf-8")

    def _harbor_trial(task: str, tid: str, parent: Path) -> TrialResult:
        return _trial(
            task,
            trial_id=tid,
            metadata={"harbor_task_id": {"path": str(parent / task)}},
        )

    # 1. With dataset_path + bare task IDs + Harbor structured paths -> promoted
    res_with_ds = run_two_speed_validation_funnel(
        diagnostic_slice_tasks=["task-a"],
        held_out_tasks=["task-b"],
        holdout_fraction=0.0,
        dataset_path=ds_root,
        diagnostic_baseline_trials=[_trial("task-a", trial_id="base_a")],
        held_out_baseline_trials=[_trial("task-b", trial_id="base_b")],
        diagnostic_runner=lambda ts: [_harbor_trial(t, f"cand_d_{t}", ds_root) for t in ts],
        held_out_runner=lambda ts: [_harbor_trial(t, f"cand_h_{t}", ds_root) for t in ts],
    )
    assert res_with_ds.promoted is True, res_with_ds.reasons

    # 2. Without dataset_path (registry dataset) + uniform single parent dir -> promoted
    cache_parent = Path("/nonexistent_cache/terminal-bench")
    res_no_ds = run_two_speed_validation_funnel(
        diagnostic_slice_tasks=["task-a"],
        held_out_tasks=["task-b"],
        holdout_fraction=0.0,
        diagnostic_baseline_trials=[_trial("task-a", trial_id="base_a")],
        held_out_baseline_trials=[_trial("task-b", trial_id="base_b")],
        diagnostic_runner=lambda ts: [_harbor_trial(t, f"cand_d_{t}", cache_parent) for t in ts],
        held_out_runner=lambda ts: [_harbor_trial(t, f"cand_h_{t}", cache_parent) for t in ts],
    )
    assert res_no_ds.promoted is True, res_no_ds.reasons

    # 3. Cross-dataset contamination between diagnostic and held-out -> rejected
    other_parent = Path("/nonexistent_cache/other-bench")
    res_cross = run_two_speed_validation_funnel(
        diagnostic_slice_tasks=["task-a"],
        held_out_tasks=["task-b"],
        holdout_fraction=0.0,
        diagnostic_baseline_trials=[_trial("task-a", trial_id="base_a")],
        held_out_baseline_trials=[_trial("task-b", trial_id="base_b")],
        diagnostic_runner=lambda ts: [_harbor_trial(t, f"cand_d_{t}", cache_parent) for t in ts],
        held_out_runner=lambda ts: [_harbor_trial(t, f"cand_h_{t}", other_parent) for t in ts],
    )
    assert res_cross.promoted is False
    assert res_cross.stopped_at_stage == "held_out_harbor"

    # 4. Wrong-dataset trial under explicit dataset_path -> rejected
    res_wrong_ds = run_two_speed_validation_funnel(
        diagnostic_slice_tasks=["task-a"],
        held_out_tasks=["task-b"],
        holdout_fraction=0.0,
        dataset_path=ds_root,
        diagnostic_runner=lambda ts: [_harbor_trial(t, f"cand_d_{t}", other_parent) for t in ts],
        held_out_runner=lambda ts: [_harbor_trial(t, f"cand_h_{t}", ds_root) for t in ts],
    )
    assert res_wrong_ds.promoted is False
    assert res_wrong_ds.stopped_at_stage == "diagnostic_slice"


# ---------------------------------------------------------------------------
# B2 (#188): Exclude regression/two-speed/post-update trials from baselines
# ---------------------------------------------------------------------------


def test_b2_two_speed_baselines_exclude_regression_and_post_update_and_tag_outputs(
    tmp_path: Path,
) -> None:
    mem = FileSystemMemory(base_path=str(tmp_path / "trials"))
    pre = _trial("task-a", trial_id="trial_pre")
    reg_meta = _trial("task-a", trial_id="trial_reg_meta", metadata={"regression_check": True})
    reg_dir = _trial(
        "task-a",
        trial_id="trial_reg_dir",
        harbor_job_dir=str(tmp_path / "jobs" / "regression_20260101_000000"),
    )
    two_speed = _trial(
        "task-a",
        trial_id="trial_two_speed",
        metadata={"two_speed_validation": True, "post_update": True},
    )
    for t in (pre, reg_meta, reg_dir, two_speed):
        mem.record_trial(t)

    picked = run_campaign._resolve_two_speed_stage_baselines(mem, ["task-a"])
    assert picked is not None
    assert [t.trial_id for t in picked] == ["trial_pre"]

    # _run_campaign_two_speed_validation tags returned trials and persists to result.json
    loop = HLLoop(memory=mem)
    state: dict[str, Any] = {}
    summary = TrialSummary(summary_id="sum_001", iteration=1)

    def _run_slice(tasks: list[str]) -> list[TrialResult]:
        out = []
        for task in tasks:
            t = _trial(task, trial_id=f"cand_{task}")
            mem.record_trial(t)
            out.append(t)
        return out

    rec = run_campaign._run_campaign_two_speed_validation(
        loop=loop,
        memory=mem,
        campaign_state=state,
        memory_path=tmp_path / "trials",
        campaign_id="camp_b2",
        summary=summary,
        diagnostic_slice_tasks=["task-a"],
        held_out_tasks=["task-b"],
        holdout_fraction=0.0,
        diagnostic_runner=_run_slice,
        held_out_runner=_run_slice,
    )
    assert rec["promoted"] is True
    reloaded = mem.get_trial("cand_task-a")
    assert reloaded.metadata.get("two_speed_validation") is True
    assert reloaded.metadata.get("post_update") is True


# ---------------------------------------------------------------------------
# B3 (#187): Falsy metadata model_used, contradiction, one-sided hints/dims
# ---------------------------------------------------------------------------


def test_b3_comparability_detects_contradictory_model_and_one_sided_hints_and_dims(
    tmp_path: Path,
) -> None:
    # 1. Falsy metadata["model_used"] == "" falls back to trial.model_used and catches contradiction
    contradicted = _trial(
        "task-a",
        trial_id="t_contra",
        model_used="gpt-5.5",
        metadata={"model_used": "", "model_config": {"provider": "openai", "model": "gpt-5.4"}},
    )
    obs = extract_trial_observation(contradicted)
    assert "worker_config" in (obs.get("conflicts") or {})

    # 2. One-sided reasoning_effort mismatch must reject promotion
    base_effort = _trial(
        "task-a",
        trial_id="b_eff",
        metadata={"model_config": {"provider": "openai", "model": "gpt-5.4", "reasoning_effort": "high"}},
    )
    cand_no_effort = _trial(
        "task-a",
        trial_id="c_eff",
        metadata={"model_config": {"provider": "openai", "model": "gpt-5.4"}},
    )
    dec_effort = evaluate_candidate_promotion(
        baseline_trials=[base_effort],
        candidate_trials=[cand_no_effort],
        gate=NonInferiorityGateConfig(),
    )
    assert dec_effort.promoted is False
    assert any("incomparable_worker_config:reasoning_effort" in r for r in dec_effort.reasons)

    # 3. Per-task one-sided missing dimension with canonical task IDs under dataset_path
    ds_root = tmp_path / "ds_b3"
    for name in ("task-a", "task-b"):
        (ds_root / name).mkdir(parents=True)
        (ds_root / name / "task.toml").write_text(f'name = "{name}"\n', encoding="utf-8")

    base_pair = [
        _trial("task-a", trial_id="ba", metadata={"task_split": "dev"}),
        _trial("task-b", trial_id="bb"),
    ]
    cand_pair = [
        _trial("ds_b3/task-a", trial_id="ca"),
        _trial("ds_b3/task-b", trial_id="cb", metadata={"task_split": "dev"}),
    ]
    dec_dim = evaluate_candidate_promotion(
        baseline_trials=base_pair,
        candidate_trials=cand_pair,
        gate=NonInferiorityGateConfig(),
        dataset_path=ds_root,
    )
    assert dec_dim.promoted is False
    assert any("incomparable_task_split:one_sided_missing" in r for r in dec_dim.reasons)


# ---------------------------------------------------------------------------
# B4 (#176/#188) & B5 (#176) & B6 (#188): Rollback binding, event guard, paired baseline
# ---------------------------------------------------------------------------


def test_b4_b5_b6_rollback_binding_event_guard_and_paired_baseline_hygiene(
    tmp_path: Path,
) -> None:
    # B4: unbound summary (not accepted, no diff/packet identity) must NOT invoke rollback_last_accepted
    calls: list[str] = []

    class _FakeEngine:
        def rollback_accepted(self, *, diff_path: str = "", packet_id: str = "") -> bool:
            calls.append(f"rollback_accepted:{diff_path}:{packet_id}")
            return True

        def rollback_last_accepted(self) -> bool:
            calls.append("rollback_last_accepted")
            return True

    unaccepted_summary = TrialSummary(
        summary_id="sum_non_codex",
        iteration=1,
        patches_applied=["local_heuristic_patch"],
    )
    assert run_campaign._summary_has_accepted_codex_update(unaccepted_summary) is False
    fake_loop = SimpleNamespace(system=SimpleNamespace(update_engine=_FakeEngine()))
    rolled = run_campaign._rollback_codex_update_after_failed_validation(
        fake_loop,
        None,
        unaccepted_summary,
        reason="gate failed",
    )
    assert rolled is False
    assert calls == []

    # B5: _record_codex_update_run_event does not overwrite last_accepted_codex_update on packet mismatch
    state: dict[str, Any] = {
        "last_accepted_codex_update": {
            "packet_id": "pkt_old",
            "failure_class": "original_class",
            "component_layer": "worker_prompt",
        }
    }
    fake_run = SimpleNamespace(
        packet=SimpleNamespace(packet_id="pkt_other"),
        review=SimpleNamespace(accepted=True, reasons=[], changed_files=["harness/x.py"]),
        final_report={
            "status": "updated",
            "summary": "changed",
            "failure_class": "new_class",
            "component_type": "tools",
            "implementation_scope": {"primary_layer": "tools"},
        },
        diff_path="diffs/pkt_other.diff",
    )
    run_campaign._record_codex_update_run_event(
        state,
        iteration=2,
        summary=unaccepted_summary,
        run=fake_run,
    )
    assert state["last_accepted_codex_update"]["failure_class"] == "original_class"
    assert state["last_accepted_codex_update"]["component_layer"] == "worker_prompt"

    # B6: _resolve_paired_baseline_trials skips infra failures & model_identity_conflict,
    # and returns only candidate-task-scoped matches on paired_incomplete.
    mem = FileSystemMemory(base_path=str(tmp_path / "mem_b6"))
    infra_t = _trial(
        "task-a",
        trial_id="t_infra",
        status=TrialStatus.ERROR,
        score=0.0,
        verified=False,
        metadata=finalized_infra_metadata(),
    )
    conflict_t = _trial(
        "task-b",
        trial_id="t_conflict",
        metadata={"model_identity_conflict": True},
    )
    extra_t = _trial("task-extra", trial_id="t_extra")
    good_t = _trial("task-a", trial_id="t_good")
    for t in (infra_t, conflict_t, extra_t, good_t):
        mem.record_trial(t)

    matched, status = run_campaign._resolve_paired_baseline_trials(
        mem,
        {},
        {"baseline_trial_ids": ["t_infra", "t_conflict", "t_extra", "t_good"]},
        {},
        [_trial("task-a", trial_id="cand_a"), _trial("task-b", trial_id="cand_b")],
    )
    assert status == "paired_incomplete"
    assert [t.trial_id for t in matched] == ["t_good"]
