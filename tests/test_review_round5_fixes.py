"""Regression tests for both defects fixed from Independent Review Round 5."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from bench.harbor import HarborRunner
from hl.memory import FileSystemMemory
from hl.types import (
    TaskDifficulty,
    TaskDomain,
    TrialResult,
    TrialStatus,
    TrialSummary,
)
import scripts.run_campaign as run_campaign


def test_r5_persisted_summary_updates_on_post_update_rollback_via_wrapper(
    tmp_path: Path,
) -> None:
    mem = FileSystemMemory(base_path=str(tmp_path / "trials"))
    summary = TrialSummary(
        summary_id="camp__summary_001",
        iteration=1,
        total_tasks=1,
        passed_tasks=0,
        failed_tasks=1,
        overall_score=0.0,
        trial_ids=["trial_001"],
        patches_applied=["codex_update:accepted"],
    )
    mem.record_summary(summary)

    class _FakeEngine:
        def rollback_accepted(self, *, packet_id: str = "", diff_path: str = "") -> bool:
            return True

    fake_loop = SimpleNamespace(system=SimpleNamespace(update_engine=_FakeEngine(), patch_count=1))
    state = run_campaign._new_campaign_state("camp", ["task-a"])

    wrapper = run_campaign._accepted_codex_update_summary(
        summary,
        diff_path=str(tmp_path / "diffs" / "codex_packet_001" / "patch.diff"),
    )
    recovered = run_campaign._recover_from_codex_validation_failure(
        fake_loop,
        mem,
        state,
        tmp_path / "trials",
        "camp",
        wrapper,
        status=1,
        failure_marker="codex_update:rolled_back_regression_gate",
        reason="post regression failed",
    )
    assert recovered is True
    persisted = mem.get_summary("camp__summary_001")
    assert persisted.patches_applied == ["codex_update:rolled_back_regression_gate"]
    assert summary.patches_applied == ["codex_update:rolled_back_regression_gate"]

    # Also verify fallback when summary wrapper has no _source_summary (resumed campaign case)
    summary2 = TrialSummary(
        summary_id="camp__summary_002",
        iteration=2,
        total_tasks=1,
        trial_ids=["trial_002"],
        patches_applied=["codex_update:accepted"],
    )
    mem.record_summary(summary2)
    resumed_wrapper = run_campaign._last_accepted_codex_update_summary(
        {
            "last_accepted_codex_update": {
                "summary_id": "camp__summary_002",
                "trial_ids": ["trial_002"],
                "patches_applied": ["codex_update:accepted"],
                "overall_score": 0.0,
                "diff_path": str(tmp_path / "diffs" / "codex_packet_002" / "patch.diff"),
                "packet_id": "codex_packet_002",
            }
        }
    )
    recovered2 = run_campaign._recover_from_codex_validation_failure(
        fake_loop,
        mem,
        state,
        tmp_path / "trials",
        "camp",
        resumed_wrapper,
        status=1,
        failure_marker="codex_update:rolled_back_frontier_regression",
        reason="resumed frontier regression",
    )
    assert recovered2 is True
    assert mem.get_summary("camp__summary_002").patches_applied == [
        "codex_update:rolled_back_frontier_regression"
    ]


@pytest.mark.parametrize(
    "extra_flags",
    [
        ["--regression-lane", "none"],
        ["--skip-post-regression"],
    ],
)
def test_r5_two_speed_validation_runs_even_when_post_regression_disabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra_flags: list[str],
) -> None:
    tasks_dir = tmp_path / "tasks"
    for name in ("t0", "t1", "t2", "t3", "t4"):
        (tasks_dir / name).mkdir(parents=True)
        (tasks_dir / name / "task.toml").write_text(f'name = "{name}"\n', encoding="utf-8")

    memory_dir = tmp_path / "trials"

    class _FakeHarborRunner(HarborRunner):
        def run_task(self, task_id: str, *args: Any, **kwargs: Any) -> TrialResult:
            return TrialResult(
                trial_id=f"trial_{task_id}",
                task_id=task_id,
                task_domain=TaskDomain.SOFTWARE_ENGINEERING,
                task_difficulty=TaskDifficulty.MEDIUM,
                status=TrialStatus.FAILED,
                score=0.0,
                verified=True,
                model_used="deepseek-chat",
                metadata={"model_config": {"provider": "deepseek", "model": "deepseek-chat"}},
            )

        def run_trial(self, task_id: str, *args: Any, **kwargs: Any) -> TrialResult:
            return self.run_task(task_id, *args, **kwargs)

    rollback_calls: list[dict[str, str]] = []

    class _FakeCodexEngine:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._accepted_run_stack: list[Any] = []
            self._last_run: Any = None

        def run_update(self, *args: Any, **kwargs: Any) -> Any:
            diff_file = memory_dir / "diffs" / "codex_packet_001" / "patch.diff"
            diff_file.parent.mkdir(parents=True, exist_ok=True)
            diff_file.write_text("diff --git a/x b/x\n", encoding="utf-8")
            run = SimpleNamespace(
                packet=SimpleNamespace(packet_id="codex_packet_001"),
                review=SimpleNamespace(accepted=True, reasons=[], changed_files=["harness/x.py"]),
                final_report={"status": "updated", "summary": "fix"},
                diff_path=str(diff_file),
                exit_code=0,
            )
            self._last_run = run
            self._accepted_run_stack.append(run)
            return run

        def rollback_accepted(self, *, packet_id: str = "", diff_path: str = "") -> bool:
            rollback_calls.append({"packet_id": packet_id, "diff_path": diff_path})
            return True

    two_speed_calls: list[dict[str, Any]] = []
    orig_two_speed = run_campaign._run_campaign_two_speed_validation

    def _spy_two_speed(**kwargs: Any) -> dict[str, Any]:
        two_speed_calls.append(kwargs)
        return orig_two_speed(**kwargs)

    import bench.harbor
    import meta.codex_update

    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-dummy-value")
    monkeypatch.setattr(bench.harbor, "HarborRunner", _FakeHarborRunner)
    monkeypatch.setattr(meta.codex_update, "CodexUpdateEngine", _FakeCodexEngine)
    monkeypatch.setattr(run_campaign, "_run_campaign_two_speed_validation", _spy_two_speed)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_campaign.py",
            "--path",
            str(tasks_dir),
            "--tasks",
            "t0,t1,t2,t3,t4",
            "--memory-path",
            str(memory_dir),
            "--goal-path",
            str(tmp_path / "goal.json"),
            "--jobs-dir",
            str(tmp_path / "jobs"),
            "--campaign-id",
            "camp_r5",
            "--iterations",
            "1",
            "--codex-update",
            "--codex-allow-dirty-baseline",
            "--two-speed-validation",
            "--two-speed-require-efficiency",
            "--skip-network-preflight",
            "--skip-pre-regression",
            "--no-rotate-tasks-per-iteration",
            *extra_flags,
        ],
    )

    rc = run_campaign.main()
    assert rc == 0
    assert len(two_speed_calls) == 1
    assert len(rollback_calls) == 1

    mem = FileSystemMemory(base_path=str(memory_dir))
    latest = mem.get_latest_summary()
    assert latest is not None
    assert latest.patches_applied == ["codex_update:rolled_back_two_speed_validation_gate"]


def test_r5_single_attempt_dedup_keeps_status_counts_consistent(tmp_path: Path) -> None:
    runner = HarborRunner()
    job_dir = tmp_path / "job_dup_counts"
    job_dir.mkdir()
    entry = {
        "id": "same-1",
        "trial_name": "task-a__1",
        "task_name": "task-a",
        "verifier_result": {"rewards": {"reward": 1.0}},
    }
    (job_dir / "result.json").write_text(
        json.dumps({"id": "job", "trial_results": [entry, entry]}),
        encoding="utf-8",
    )
    res = runner.parse_job_dir(job_dir, task_id="task-a")
    assert res.metadata["harbor_trial_result_count"] == 1
    assert res.metadata["job_result_status_counts"]["trial_results"] == 1
