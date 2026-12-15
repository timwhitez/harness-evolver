"""Tests for campaign duration targets, signal/disk/docker guardrails, run_hl.sh, and cleanup_hl.sh."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from hl.goals import GoalStore
from hl.types import TaskDifficulty, TaskDomain, TrialResult, TrialStatus, TrialSummary
import scripts.run_campaign as run_campaign

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_minimal_models_yaml(path: Path, *, orchestrator_context_window: int | None = None) -> None:
    extra_block = ""
    if orchestrator_context_window is not None:
        extra_block = f"""
  orchestrator:
    runner: codex
    model: MiniMax-M4
    reasoning:
      effort: max
    sandbox: danger-full-access
    extra:
      codex_provider: minimax
      codex_wire_api: responses
      model_context_window: {orchestrator_context_window}
"""
    path.write_text(
        f"""
roles:
  worker:
    provider: openai_compatible
    base_url: http://127.0.0.1:8000/v1
    api_key_env: TEST_API_KEY
    model: test-model
    reasoning:
      effort: none
{extra_block}
"""
    )


def _write_task_catalog(root: Path, count: int = 6) -> Path:
    dataset_dir = root / "terminal-bench"
    for idx in range(1, count + 1):
        task_dir = dataset_dir / f"task-{idx:02d}"
        task_dir.mkdir(parents=True, exist_ok=True)
        (task_dir / "task.toml").write_text(
            '[metadata]\n'
            'difficulty = "easy"\n'
            'category = "software-engineering"\n'
        )
        (task_dir / "instruction.md").write_text(f"Solve task-{idx:02d}\n")
    return dataset_dir


# ---------------------------------------------------------------------------
# 1. Duration parsing & iteration limit behavior
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, None),
        ("", None),
        ("   ", None),
        ("0", None),
        ("0s", None),
        ("0m", None),
        ("0h0m0s", None),
        (0, None),
        (0.0, None),
        ("3600", 3600.0),
        (3600, 3600.0),
        ("0.5", 0.5),
        ("90s", 90.0),
        ("0.5s", 0.5),
        ("30m", 1800.0),
        ("2h", 7200.0),
        ("1h30m", 5400.0),
        ("1d", 86400.0),
        ("1d2h3m4s", 93784.0),
        ("1.5h", 5400.0),
        ("2H 30M", 9000.0),
    ],
)
def test_parse_duration_seconds_valid_values(raw, expected):
    assert run_campaign._parse_duration_seconds(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "-1",
        "-30m",
        "-0",
        "-0.5",
        -5,
        "1h-30m",
        "abc",
        "10x",
        "1h2h",
        "h",
        "1.2.3s",
        True,
        float("inf"),
        float("nan"),
    ],
)
def test_parse_duration_seconds_rejects_invalid_and_negative(raw):
    with pytest.raises(ValueError):
        run_campaign._parse_duration_seconds(raw)


def test_iteration_limit_rejects_negative_and_ignores_config_when_duration_set():
    parser = argparse.ArgumentParser(prog="run_campaign.py")
    trials_config = {"hl_loop": {"max_iterations": 7}}

    # Negative --iterations rejected cleanly
    with pytest.raises(SystemExit) as exc_info:
        run_campaign._iteration_limit(
            SimpleNamespace(iterations=-1, duration=None),
            trials_config,
            parser,
        )
    assert exc_info.value.code == 2

    # 0 preserved as unlimited
    assert (
        run_campaign._iteration_limit(
            SimpleNamespace(iterations=0, duration=None),
            trials_config,
            parser,
        )
        == 0
    )

    # Without --duration, falls back to trials_config.hl_loop.max_iterations
    assert (
        run_campaign._iteration_limit(
            SimpleNamespace(iterations=None, duration=None),
            trials_config,
            parser,
        )
        == 7
    )

    # With --duration set and --iterations None, ignores trials_config.hl_loop.max_iterations
    assert (
        run_campaign._iteration_limit(
            SimpleNamespace(iterations=None, duration="30m"),
            trials_config,
            parser,
            requested_duration_seconds=1800.0,
        )
        is None
    )

    # Explicit --iterations still honored alongside --duration
    assert (
        run_campaign._iteration_limit(
            SimpleNamespace(iterations=4, duration="30m"),
            trials_config,
            parser,
            requested_duration_seconds=1800.0,
        )
        == 4
    )


def test_explicit_requested_duration_target_complete():
    assert run_campaign._explicit_requested_duration_target_complete(None, 9999.0) is False
    assert run_campaign._explicit_requested_duration_target_complete(0.0, 9999.0) is False
    assert run_campaign._explicit_requested_duration_target_complete(60.0, 59.9) is False
    assert run_campaign._explicit_requested_duration_target_complete(60.0, 60.0) is True
    assert run_campaign._explicit_requested_duration_target_complete(60.0, 75.5) is True


def test_cli_tasks_per_iteration_alias_and_negative_iterations_error(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    models_path = tmp_path / "models.yaml"
    _write_minimal_models_yaml(models_path)
    env_path = tmp_path / ".env"
    env_path.write_text("TEST_API_KEY=\n")
    dataset_dir = _write_task_catalog(tmp_path, count=6)

    completed = subprocess.run(
        [
            sys.executable,
            "scripts/run_campaign.py",
            "--path",
            str(dataset_dir),
            "--task-selection",
            "random",
            "--tasks-per-iteration",
            "3",
            "--duration",
            "1h30m",
            "--dry-run",
            "--models-config",
            str(models_path),
            "--env-file",
            str(env_path),
            "--memory-path",
            str(tmp_path / "trials"),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(completed.stdout)
    assert len(payload["pending_tasks"]) == 3
    assert payload["requested_duration_seconds"] == 5400.0
    assert payload["elapsed_wall_time_seconds"] == 0.0
    assert payload["duration_stop_condition"] is True
    assert payload["iterations_requested_audit"] is None
    assert payload["iterations_stop_condition"] is False
    assert payload["loop_limit_contract"]["all_loops"]["time_limit_stop_condition"] is False
    assert payload["loop_limit_contract"]["master_loop"]["time_limit_stop_condition"] is False
    assert payload["loop_limit_contract"]["goal_budgets"]["wall_time_budget_stop_condition"] is False

    # Negative --iterations exits with code 2
    bad_iter = subprocess.run(
        [
            sys.executable,
            "scripts/run_campaign.py",
            "--task",
            "fix-git",
            "--iterations",
            "-2",
            "--dry-run",
            "--models-config",
            str(models_path),
            "--env-file",
            str(env_path),
            "--memory-path",
            str(tmp_path / "trials"),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_iter.returncode == 2
    assert "--iterations" in bad_iter.stderr

    # Invalid --duration exits with code 2
    bad_dur = subprocess.run(
        [
            sys.executable,
            "scripts/run_campaign.py",
            "--task",
            "fix-git",
            "--duration",
            "-10m",
            "--dry-run",
            "--models-config",
            str(models_path),
            "--env-file",
            str(env_path),
            "--memory-path",
            str(tmp_path / "trials"),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_dur.returncode == 2
    assert "--duration" in bad_dur.stderr


# ---------------------------------------------------------------------------
# 2. Campaign runtime behaviors: duration exit, disk guardrail, SIGTERM,
#    between-round docker cleanup, model_context_window forwarding
# ---------------------------------------------------------------------------


def _setup_inprocess_campaign_mocks(
    monkeypatch,
    tmp_path: Path,
    *,
    extra_argv: list[str],
    on_run_iteration,
    orchestrator_context_window: int | None = None,
):
    tmp_path.mkdir(parents=True, exist_ok=True)
    models_path = tmp_path / "models.yaml"
    _write_minimal_models_yaml(
        models_path,
        orchestrator_context_window=orchestrator_context_window,
    )
    env_path = tmp_path / ".env"
    env_path.write_text("TEST_API_KEY=dummy-test-value\n")
    trials_path = tmp_path / "trials.yaml"
    trials_path.write_text(
        """
hl_loop:
  max_iterations: 50
goal:
  objective: "Improve TerminalBench harness score"
  status: active
  token_budget: 10000000
  token_budget_scope: iteration
  wall_time_budget_seconds: null
"""
    )
    memory_path = tmp_path / "trials"

    class FakeHLLoop:
        def __init__(self, memory, goal_store=None, campaign_id="local"):
            self.memory = memory
            self.goal_store = goal_store
            self.campaign_id = campaign_id
            self.iteration = 0
            self.max_iterations = None
            self.patience = None
            self.min_improvement = 0.01
            self.resumed_summary_ids = {}
            self.regression_holdout_fraction = 0.0
            self.regression_holdout_seed = 0
            self._update_engine = None
            self.system = SimpleNamespace(
                update_engine=None,
                set_update_engine=self._set_update_engine,
            )

        def _set_update_engine(self, engine):
            self._update_engine = engine
            self.system.update_engine = engine

        def should_continue(self) -> bool:
            if self.goal_store is not None:
                goal = self.goal_store.get_goal()
                if goal is not None and goal.status in {"complete", "stopped"}:
                    return False
            return True

        def run_iteration(self, **kwargs):
            self.iteration += 1
            return on_run_iteration(self, **kwargs)

    import hl.loop as hl_loop_mod
    import scripts.run_trial as run_trial_mod

    monkeypatch.setattr(hl_loop_mod, "HLLoop", FakeHLLoop)
    monkeypatch.setattr(run_trial_mod, "_require_worker_api_key", lambda *a, **kw: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "scripts/run_campaign.py",
            "--task",
            "task-alpha",
            "--campaign-id",
            "test-camp",
            "--models-config",
            str(models_path),
            "--env-file",
            str(env_path),
            "--trials-config",
            str(trials_path),
            "--memory-path",
            str(memory_path),
            "--skip-network-preflight",
            "--regression-lane",
            "none",
            *extra_argv,
        ],
    )
    return memory_path


def _make_passed_trial_and_summary(loop, *, on_trial_recorded=None):
    trial = TrialResult(
        trial_id=f"task-alpha__iter{loop.iteration}",
        task_id="task-alpha",
        task_domain=TaskDomain.SOFTWARE_ENGINEERING,
        task_difficulty=TaskDifficulty.EASY,
        status=TrialStatus.PASSED,
        score=1.0,
        verified=True,
    )
    loop.memory.record_trial(trial)
    summary = TrialSummary(
        summary_id=f"summary_{loop.iteration:03d}",
        trial_ids=[trial.trial_id],
        total_tasks=1,
        passed=1,
        overall_score=1.0,
    )
    loop.memory.record_summary(summary)
    if on_trial_recorded is not None:
        on_trial_recorded(trial=trial, iteration=loop.iteration, summary_id=summary.summary_id)
    return summary


def test_duration_stops_cleanly_at_round_boundary_and_keeps_goal_active(
    monkeypatch, tmp_path, capsys
):
    fake_clock = [1000.0]
    monkeypatch.setattr(run_campaign.time, "monotonic", lambda: fake_clock[0])

    rounds_completed: list[int] = []

    def on_run_iteration(loop, **kwargs):
        # Advance clock by 40s per round; duration target is 60s, so round 1 (40s)
        # continues, round 2 finishes completely (80s >= 60s) and stops at round boundary.
        fake_clock[0] += 40.0
        rounds_completed.append(loop.iteration)
        return _make_passed_trial_and_summary(
            loop,
            on_trial_recorded=kwargs.get("on_trial_recorded"),
        )

    memory_path = _setup_inprocess_campaign_mocks(
        monkeypatch,
        tmp_path,
        extra_argv=["--duration", "60s", "--min-free-disk-gb", "0"],
        on_run_iteration=on_run_iteration,
    )

    exit_code = run_campaign.main()
    assert exit_code == 0
    assert rounds_completed == [1, 2]

    stdout = capsys.readouterr().out
    report = json.loads(stdout)
    assert report["stopped_reason"] == "explicit user requested duration target reached"
    assert report["requested_duration_seconds"] == 60.0
    assert report["elapsed_wall_time_seconds"] == 80.0
    assert report["iterations_completed"] == 2
    assert report["iterations_requested_audit"] is None

    # Generic goal must stay active (duration target is not goal completion)
    goal = GoalStore(memory_path / "goals" / "test-camp.json").get_goal()
    assert goal is not None
    assert goal.status == "active"

    # Loop-limit contract keeps time_limit_stop_condition / wall_time_budget_stop_condition False
    contract = report["loop_limit_contract"]
    assert contract["all_loops"]["time_limit_stop_condition"] is False
    assert contract["master_loop"]["time_limit_stop_condition"] is False
    assert contract["goal_budgets"]["wall_time_budget_stop_condition"] is False


def test_duration_checked_at_loop_entry_and_sigint_exits_130(monkeypatch, tmp_path, capsys):
    # Loop entry check: if elapsed already >= requested duration before round 1 starts,
    # stops cleanly before invoking any round.
    ticks = iter([100.0, 200.0, 200.0, 200.0])
    monkeypatch.setattr(run_campaign.time, "monotonic", lambda: next(ticks, 200.0))
    ran: list[int] = []
    _setup_inprocess_campaign_mocks(
        monkeypatch,
        tmp_path / "entry",
        extra_argv=["--duration", "60s", "--min-free-disk-gb", "0"],
        on_run_iteration=lambda loop, **kw: ran.append(loop.iteration),
    )
    assert run_campaign.main() == 0
    assert ran == []
    entry_report = json.loads(capsys.readouterr().out)
    assert entry_report["stopped_reason"] == "explicit user requested duration target reached"
    assert entry_report["requested_duration_seconds"] == 60.0
    assert entry_report["iterations_completed"] == 0

    # SIGINT flushes state/report and exits 130
    def interrupt_sigint(loop, **kwargs):
        os.kill(os.getpid(), signal.SIGINT)
        raise AssertionError("SIGINT should have interrupted")

    monkeypatch.setattr(run_campaign.time, "monotonic", lambda: 10.0)
    _setup_inprocess_campaign_mocks(
        monkeypatch,
        tmp_path / "sigint",
        extra_argv=["--iterations", "3", "--min-free-disk-gb", "0"],
        on_run_iteration=interrupt_sigint,
    )
    assert run_campaign.main() == 128 + signal.SIGINT
    sigint_report = json.loads(capsys.readouterr().out)
    assert sigint_report["stopped_reason"] == "external cancellation (signal SIGINT)"


def test_between_round_docker_cleanup_failure_logs_warning_and_continues(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setattr(
        run_campaign.subprocess,
        "run",
        lambda argv, **kw: SimpleNamespace(returncode=1, stdout="", stderr="docker daemon busy"),
    )
    _setup_inprocess_campaign_mocks(
        monkeypatch,
        tmp_path,
        extra_argv=[
            "--iterations",
            "1",
            "--min-free-disk-gb",
            "0",
            "--docker-cleanup-between-rounds",
        ],
        on_run_iteration=lambda loop, **kw: _make_passed_trial_and_summary(
            loop, on_trial_recorded=kw.get("on_trial_recorded")
        ),
    )
    assert run_campaign.main() == 0
    captured = capsys.readouterr()
    assert "between-round docker cleanup failed" in captured.err
    report = json.loads(captured.out)
    assert report["iterations_completed"] == 1
    assert report["resource_guardrail_events"][0]["ok"] is False


def test_disk_space_guardrail_unit_and_campaign_stop(monkeypatch, tmp_path, capsys):
    # Disabled when <= 0
    disabled = run_campaign._check_disk_space_guardrail(tmp_path, min_free_gb=0.0)
    assert disabled["enabled"] is False
    assert disabled["ok"] is True

    # Low free GiB fails
    gib = 1024**3
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _p: shutil._ntuple_diskusage(100 * gib, 85 * gib, 15 * gib),
    )
    low_free = run_campaign._check_disk_space_guardrail(tmp_path, min_free_gb=25.0)
    assert low_free["ok"] is False
    assert "free" in low_free["reason"]

    # High used% (> 92%) fails even if free GiB >= 25
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _p: shutil._ntuple_diskusage(1000 * gib, 930 * gib, 70 * gib),
    )
    high_pct = run_campaign._check_disk_space_guardrail(tmp_path, min_free_gb=25.0)
    assert high_pct["ok"] is False
    assert "92.0%" in high_pct["reason"]

    # Healthy disk passes (e.g. 87% used, 122 GiB free)
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _p: shutil._ntuple_diskusage(937 * gib, 815 * gib, 122 * gib),
    )
    healthy = run_campaign._check_disk_space_guardrail(tmp_path, min_free_gb=25.0)
    assert healthy["ok"] is True

    # In-process campaign stops cleanly before running any task when disk guardrail violated
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _p: shutil._ntuple_diskusage(100 * gib, 90 * gib, 10 * gib),
    )
    invoked = []

    def should_not_run(loop, **kwargs):
        invoked.append(loop.iteration)
        return _make_passed_trial_and_summary(loop)

    memory_path = _setup_inprocess_campaign_mocks(
        monkeypatch,
        tmp_path,
        extra_argv=["--iterations", "3", "--min-free-disk-gb", "5", "--max-disk-used-pct", "89"],
        on_run_iteration=should_not_run,
    )
    exit_code = run_campaign.main()
    assert exit_code == 0
    assert invoked == []

    report = json.loads(capsys.readouterr().out)
    assert report["stopped_reason"] == "insufficient free disk space"
    assert report["iterations_completed"] == 0
    assert report["resource_guardrail_events"][0]["type"] == "disk_space_guardrail"
    assert (memory_path / "summaries" / "test-camp_campaign.json").exists()
    assert (memory_path / "summaries" / "test-camp_campaign_state.json").exists()


def test_sigterm_flushes_state_report_and_restores_handlers(monkeypatch, tmp_path, capsys):
    orig_sigterm = signal.getsignal(signal.SIGTERM)
    orig_sigint = signal.getsignal(signal.SIGINT)

    def interrupt_on_round_2(loop, **kwargs):
        if loop.iteration == 1:
            return _make_passed_trial_and_summary(
                loop,
                on_trial_recorded=kwargs.get("on_trial_recorded"),
            )
        os.kill(os.getpid(), signal.SIGTERM)
        raise AssertionError("SIGTERM should have interrupted round 2")

    memory_path = _setup_inprocess_campaign_mocks(
        monkeypatch,
        tmp_path,
        extra_argv=["--iterations", "5", "--min-free-disk-gb", "0"],
        on_run_iteration=interrupt_on_round_2,
    )

    exit_code = run_campaign.main()
    assert exit_code == 128 + signal.SIGTERM
    assert signal.getsignal(signal.SIGTERM) == orig_sigterm
    assert signal.getsignal(signal.SIGINT) == orig_sigint

    report = json.loads(capsys.readouterr().out)
    assert report["stopped_reason"] == "external cancellation (signal SIGTERM)"
    assert report["iterations_completed"] == 1
    persisted = json.loads((memory_path / "summaries" / "test-camp_campaign.json").read_text())
    assert persisted["stopped_reason"] == "external cancellation (signal SIGTERM)"
    assert (memory_path / "summaries" / "test-camp_campaign_state.json").exists()


def test_between_round_docker_cleanup_runs_hl_containers_only(monkeypatch, tmp_path, capsys):
    cleanup_calls: list[list[str]] = []

    def fake_subprocess_run(argv, **kwargs):
        cleanup_calls.append(list(argv))
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr(run_campaign.subprocess, "run", fake_subprocess_run)

    def on_run_iteration(loop, **kwargs):
        return _make_passed_trial_and_summary(
            loop,
            on_trial_recorded=kwargs.get("on_trial_recorded"),
        )

    _setup_inprocess_campaign_mocks(
        monkeypatch,
        tmp_path,
        extra_argv=[
            "--iterations",
            "2",
            "--min-free-disk-gb",
            "0",
            "--docker-cleanup-between-rounds",
        ],
        on_run_iteration=on_run_iteration,
    )

    exit_code = run_campaign.main()
    assert exit_code == 0
    _ = capsys.readouterr()

    docker_calls = [cmd for cmd in cleanup_calls if any("docker_cleanup.py" in part for part in cmd)]
    assert len(docker_calls) == 2
    for cmd in docker_calls:
        assert "--mode" in cmd
        assert cmd[cmd.index("--mode") + 1] == "containers"
        assert "--execute" in cmd
        assert "--volumes" not in cmd
        assert "volume" not in " ".join(cmd)


def test_model_context_window_forwarded_only_when_codex_engine_accepts_it(
    monkeypatch, tmp_path, capsys
):
    import meta.codex_update as codex_update_mod

    captured_with: list[dict] = []
    captured_without: list[dict] = []

    class EngineWithContextWindow:
        def __init__(self, *, model_context_window=None, **kwargs):
            captured_with.append({"model_context_window": model_context_window, **kwargs})

    class EngineWithoutContextWindow:
        def __init__(
            self,
            *,
            repo_root=None,
            codex_bin=None,
            model=None,
            sandbox=None,
            reasoning_effort=None,
            provider_name=None,
            provider_base_url=None,
            provider_env_key=None,
            provider_wire_api=None,
            provider_requires_openai_auth=None,
            codex_home=None,
            codex_config_home=None,
            timeout_seconds=None,
            allow_dirty_baseline=False,
            events_dir=None,
            dry_run=False,
            env_file=None,
            goal_store=None,
        ):
            captured_without.append({"model": model})

    def stop_after_one(loop, **kwargs):
        return _make_passed_trial_and_summary(
            loop,
            on_trial_recorded=kwargs.get("on_trial_recorded"),
        )

    # Case 1: Engine accepts model_context_window -> forwarded
    monkeypatch.setattr(codex_update_mod, "CodexUpdateEngine", EngineWithContextWindow)
    _setup_inprocess_campaign_mocks(
        monkeypatch,
        tmp_path / "with_cw",
        extra_argv=["--iterations", "1", "--codex-update", "--min-free-disk-gb", "0"],
        on_run_iteration=stop_after_one,
        orchestrator_context_window=500000,
    )
    assert run_campaign.main() == 0
    _ = capsys.readouterr()
    assert len(captured_with) == 1
    assert captured_with[0]["model_context_window"] == 500000

    # Case 2: Engine does NOT accept model_context_window -> omitted cleanly (no TypeError)
    monkeypatch.setattr(codex_update_mod, "CodexUpdateEngine", EngineWithoutContextWindow)
    _setup_inprocess_campaign_mocks(
        monkeypatch,
        tmp_path / "without_cw",
        extra_argv=["--iterations", "1", "--codex-update", "--min-free-disk-gb", "0"],
        on_run_iteration=stop_after_one,
        orchestrator_context_window=500000,
    )
    assert run_campaign.main() == 0
    _ = capsys.readouterr()
    assert len(captured_without) == 1
    assert captured_without[0]["model"] == "MiniMax-M4"


# ---------------------------------------------------------------------------
# 3. run_hl.sh CLI, preflight, resource guardrails, and all 3 modes (--dry-run)
# ---------------------------------------------------------------------------


def _run_hl_dry_run(tmp_path: Path, args: list[str], *, extra_env: dict[str, str] | None = None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    models_path = tmp_path / "models.yaml"
    if not models_path.exists():
        _write_minimal_models_yaml(models_path)
    env_path = tmp_path / ".env.local"
    secret_sentinel = "dummy-sentinel-never-echo-9876543210"
    if not env_path.exists():
        env_path.write_text(f"TEST_API_KEY={secret_sentinel}\n")
    dataset_dir = tmp_path / "terminal-bench"
    if not dataset_dir.exists():
        _write_task_catalog(tmp_path, count=6)

    env = os.environ.copy()
    env["HL_PYTHON"] = sys.executable
    if extra_env:
        env.update(extra_env)

    completed = subprocess.run(
        [
            str(REPO_ROOT / "run_hl.sh"),
            *args,
            "--dry-run",
            "--",
            "--path",
            str(dataset_dir),
            "--models-config",
            str(models_path),
            "--env-file",
            str(env_path),
            "--memory-path",
            str(tmp_path / "trials"),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert secret_sentinel not in completed.stdout
    assert secret_sentinel not in completed.stderr
    return completed


def test_run_hl_sh_is_executable_and_validates_args():
    script = REPO_ROOT / "run_hl.sh"
    assert script.is_file()
    assert os.access(script, os.X_OK)

    help_proc = subprocess.run([str(script), "--help"], capture_output=True, text=True, check=False)
    assert help_proc.returncode == 0
    assert "-i, --iterations" in help_proc.stdout
    assert "-t, --duration" in help_proc.stdout

    # Hard cap concurrency <= 2
    bad_j = subprocess.run([str(script), "-j", "3", "--dry-run"], capture_output=True, text=True, check=False)
    assert bad_j.returncode == 2
    assert "cap" in bad_j.stderr.lower()

    # Negative iterations rejected
    bad_i = subprocess.run([str(script), "-i", "-1", "--dry-run"], capture_output=True, text=True, check=False)
    assert bad_i.returncode == 2

    # Non-positive tasks-per-iteration rejected
    bad_n = subprocess.run([str(script), "-n", "0", "--dry-run"], capture_output=True, text=True, check=False)
    assert bad_n.returncode == 2

    # Unknown option rejected
    bad_opt = subprocess.run([str(script), "--unknown-flag"], capture_output=True, text=True, check=False)
    assert bad_opt.returncode == 2


def test_run_hl_sh_dry_run_all_three_modes_and_resource_guardrails(tmp_path):
    # Mode 1: Default unlimited (iterations=0, duration=None, token/wall-time budgets cleared)
    unlimited = _run_hl_dry_run(tmp_path, [], extra_env={"HL_MAX_DISK_USED_PCT": "95"})
    assert unlimited.returncode == 0, unlimited.stderr
    payload_unlimited = json.loads(unlimited.stdout)
    assert payload_unlimited["iterations_requested_audit"] == 0
    assert payload_unlimited["iterations_stop_condition"] is False
    assert payload_unlimited["requested_duration_seconds"] is None
    assert payload_unlimited["duration_stop_condition"] is False
    assert payload_unlimited["codex_update"] is True
    assert payload_unlimited["docker_cleanup_between_rounds"] is True
    assert payload_unlimited["min_free_disk_gb"] == 25.0
    assert payload_unlimited["max_disk_used_pct"] == 95.0
    assert payload_unlimited["round_task_concurrency"] == 1
    assert payload_unlimited["task_rotation"]["enabled"] is True
    assert len(payload_unlimited["pending_tasks"]) == 5
    assert payload_unlimited["goal"]["goal"]["token_budget"] is None
    assert payload_unlimited["goal"]["goal"]["wall_time_budget_seconds"] is None

    # Mode 2: Fixed rounds (-i 10 -n 3)
    fixed_rounds = _run_hl_dry_run(tmp_path, ["-i", "10", "-n", "3"])
    assert fixed_rounds.returncode == 0, fixed_rounds.stderr
    payload_rounds = json.loads(fixed_rounds.stdout)
    assert payload_rounds["iterations_requested_audit"] == 10
    assert payload_rounds["iterations_stop_condition"] is True
    assert payload_rounds["requested_duration_seconds"] is None
    assert payload_rounds["duration_stop_condition"] is False
    assert len(payload_rounds["pending_tasks"]) == 3

    # Mode 3: Fixed wall-clock duration (-t 30m)
    fixed_duration = _run_hl_dry_run(tmp_path, ["-t", "30m"])
    assert fixed_duration.returncode == 0, fixed_duration.stderr
    payload_dur = json.loads(fixed_duration.stdout)
    assert payload_dur["iterations_requested_audit"] == 0
    assert payload_dur["iterations_stop_condition"] is False
    assert payload_dur["requested_duration_seconds"] == 1800.0
    assert payload_dur["duration_stop_condition"] is True

    # Combined (-i 5 -t 1h30m --no-codex-update --campaign-id custom-id)
    combined = _run_hl_dry_run(
        tmp_path,
        ["-i", "5", "-t", "1h30m", "--no-codex-update", "--campaign-id", "custom-id"],
    )
    assert combined.returncode == 0, combined.stderr
    payload_combined = json.loads(combined.stdout)
    assert payload_combined["iterations_requested_audit"] == 5
    assert payload_combined["requested_duration_seconds"] == 5400.0
    assert payload_combined["codex_update"] is False

    # Concurrency auto-drop when MemAvailable < concurrency-2 threshold
    dropped = _run_hl_dry_run(
        tmp_path,
        ["-j", "2"],
        extra_env={"HL_CONCURRENCY_2_MIN_MEM_GIB": "999999"},
    )
    assert dropped.returncode == 0, dropped.stderr
    assert "auto-dropping concurrency" in dropped.stderr
    payload_dropped = json.loads(dropped.stdout)
    assert payload_dropped["round_task_concurrency"] == 1

    for override in (["--max-disk-used-pct=0.01"], ["--max-disk-used-pct", "0.01"]):
        blocked = subprocess.run(
            [str(REPO_ROOT / "run_hl.sh"), "--dry-run", "--", *override],
            capture_output=True, text=True, check=False,
        )
        assert blocked.returncode != 0
        assert "0.01% maximum" in blocked.stderr

    disabled = _run_hl_dry_run(
        tmp_path, [], extra_env={"HL_MIN_FREE_DISK_GB": "0", "HL_MAX_DISK_USED_PCT": "0.01"}
    )
    assert disabled.returncode == 0, disabled.stderr

    # Disk preflight blocks launch when free disk < minimum threshold
    disk_blocked = _run_hl_dry_run(
        tmp_path,
        [],
        extra_env={"HL_MIN_FREE_DISK_GB": "999999"},
    )
    assert disk_blocked.returncode != 0
    assert "root filesystem /" in disk_blocked.stderr


def test_run_hl_sh_exports_bounded_rust_env_without_pinning_worker_bin(tmp_path):
    """Finding #33-1: run_hl.sh must not auto-export HL_WORKER_RUST_BIN, while preserving explicit overrides."""
    # Isolated fake repo root containing a fake python probe and fake release worker binary
    fake_repo = tmp_path / "repo"
    (fake_repo / "config").mkdir(parents=True)
    (fake_repo / "config" / "models.yaml").write_text("roles: {}\n")
    (fake_repo / "scripts").mkdir(parents=True)
    (fake_repo / "scripts" / "run_campaign.py").write_text("# stub\n")
    release_bin = fake_repo / "crates" / "hl-worker-core" / "target" / "release" / "hl-worker-core"
    release_bin.parent.mkdir(parents=True)
    release_bin.write_text("#!/bin/sh\nexit 0\n")
    release_bin.chmod(0o755)

    probe_py = fake_repo / "probe_py.sh"
    probe_py.write_text(
        "#!/usr/bin/env bash\n"
        'bin_set="false"\n'
        'if [[ "${HL_WORKER_RUST_BIN+set}" == "set" ]]; then bin_set="true"; fi\n'
        'printf \'{"CARGO_BUILD_JOBS":"%s","RUST_TEST_THREADS":"%s","HL_WORKER_RUST_BIN":"%s","HL_WORKER_RUST_BIN_SET":%s}\\n\' '
        '"${CARGO_BUILD_JOBS:-}" "${RUST_TEST_THREADS:-}" "${HL_WORKER_RUST_BIN:-}" "$bin_set"\n'
    )
    probe_py.chmod(0o755)

    env = os.environ.copy()
    env.pop("CARGO_BUILD_JOBS", None)
    env.pop("RUST_TEST_THREADS", None)
    env.pop("HL_WORKER_RUST_BIN", None)
    env["HL_REPO_ROOT"] = str(fake_repo)
    env["HL_PYTHON"] = str(probe_py)

    proc = subprocess.run(
        [str(REPO_ROOT / "run_hl.sh"), "--dry-run"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    exported = json.loads(proc.stdout)
    assert exported["CARGO_BUILD_JOBS"] == "4"
    assert exported["RUST_TEST_THREADS"] == "4"
    assert exported["HL_WORKER_RUST_BIN_SET"] is False
    assert exported["HL_WORKER_RUST_BIN"] == ""
    assert "Using prebuilt release Rust worker binary" not in proc.stderr

    # Explicit caller-supplied HL_WORKER_RUST_BIN must be preserved unchanged
    custom_bin = tmp_path / "custom-worker-bin"
    custom_bin.write_text("#!/bin/sh\nexit 0\n")
    custom_bin.chmod(0o755)
    env_explicit = env.copy()
    env_explicit["HL_WORKER_RUST_BIN"] = str(custom_bin)
    proc_explicit = subprocess.run(
        [str(REPO_ROOT / "run_hl.sh"), "--dry-run"],
        cwd=REPO_ROOT,
        env=env_explicit,
        capture_output=True,
        text=True,
        check=True,
    )
    exported_explicit = json.loads(proc_explicit.stdout)
    assert exported_explicit["HL_WORKER_RUST_BIN_SET"] is True
    assert exported_explicit["HL_WORKER_RUST_BIN"] == str(custom_bin)


# ---------------------------------------------------------------------------
# 4. cleanup_hl.sh isolated tests (dry-run, garbage removal, strict preservation)
# ---------------------------------------------------------------------------


def _populate_fake_repo(root: Path) -> tuple[list[Path], list[Path], list[Path]]:
    """Create a fake repo layout returning (default_garbage, optional_garbage, strictly_preserved)."""
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)

    # Tracked files (must be preserved even if named *.log)
    tracked_readme = root / "README.md"
    tracked_readme.write_text("# Tracked\n")
    tracked_log = root / "tracked.log"
    tracked_log.write_text("tracked file must stay\n")
    gitkeeps = [
        root / "jobs" / ".gitkeep",
        root / "trials" / "runs" / ".gitkeep",
        root / "trials" / "summaries" / ".gitkeep",
        root / "trials" / "diffs" / ".gitkeep",
    ]
    for gk in gitkeeps:
        gk.parent.mkdir(parents=True, exist_ok=True)
        gk.write_text("")
    subprocess.run(
        ["git", "add", "README.md", "tracked.log", *[str(p.relative_to(root)) for p in gitkeeps]],
        cwd=root,
        check=True,
    )
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=root, check=True)

    # Strictly preserved untracked/local assets
    preserved = [
        tracked_readme,
        tracked_log,
        *gitkeeps,
        root / ".env",
        root / ".env.local",
        root / "config" / "local.yaml",
        root / "config" / "local.yml",
        root / ".codex" / "teacher-home" / "config.toml",
        root / ".claude" / "settings.local.json",
        root / ".venv" / "bin" / "python",
        root / "harness_evolver.egg-info" / "PKG-INFO",
        root / "terminal-bench-tasks" / "terminal-bench" / "fix-git" / "task.toml",
        root / "terminal-bench" / "readme.txt",
    ]
    for path in preserved:
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("preserve me\n")

    # Runtime garbage removed by default
    default_garbage = [
        root / "jobs" / "2026-12-14__job1" / "result.json",
        root / "trials" / "runs" / "task__1" / "result.json",
        root / "trials" / "summaries" / "hl_campaign.json",
        root / "trials" / "diffs" / "codex_packet_1" / "git.diff",
        root / "trials" / "analysis" / "hl" / "summary_001" / "overview.md",
        root / "trials" / "goals" / "hl.json",
        root / "trials" / "memory" / "component_lessons" / "lesson.md",
        root / "trials" / "regressions" / "scope" / "fix-git.json",
        root / "trials" / "submissions" / "sub.json",
        root / "trials" / "background_logs" / "hl.log",
        root / "trials" / "report_lint_scratch" / "lint.json",
        root / ".pytest_cache" / "v" / "cache" / "lastfailed",
        root / ".mypy_cache" / "3.12" / "meta.json",
        root / ".ruff_cache" / "cache.bin",
        root / ".coverage",
        root / "coverage.xml",
        root / "htmlcov" / "index.html",
        root / "untracked.log",
        root / "scratch.tmp",
        root / "old.bak",
        root / "patch.orig",
    ]
    for path in default_garbage:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("garbage\n")

    # Optional garbage preserved unless --clean-cache / --clean-rust-target
    optional_garbage = [
        root / "trials" / "cache" / "verifier" / "pkg.whl",
        root / "crates" / "hl-worker-core" / "target" / "release" / "hl-worker-core",
    ]
    for path in optional_garbage:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("cached artifact\n")

    return default_garbage, optional_garbage, preserved


def test_cleanup_hl_sh_dry_run_and_selective_cleanup(tmp_path):
    script = REPO_ROOT / "cleanup_hl.sh"
    assert script.is_file()
    assert os.access(script, os.X_OK)

    default_garbage, optional_garbage, preserved = _populate_fake_repo(tmp_path)
    env = os.environ.copy()
    env["HL_REPO_ROOT"] = str(tmp_path)
    env["HL_PYTHON"] = sys.executable

    # 1. --dry-run must NOT delete anything
    dry = subprocess.run(
        [str(script), "--dry-run", "--skip-docker"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[dry-run]" in dry.stdout
    for path in [*default_garbage, *optional_garbage, *preserved]:
        assert path.exists(), f"--dry-run must not delete {path}"

    # 2. Real cleanup (default flags + --skip-docker): deletes runtime garbage, preserves all protected & optional
    real = subprocess.run(
        [str(script), "--skip-docker"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[cleanup_hl] done." in real.stdout
    for path in default_garbage:
        assert not path.exists(), f"expected garbage to be removed: {path}"
    for path in optional_garbage:
        assert path.exists(), f"expected optional cache/target to remain by default: {path}"
    for path in preserved:
        assert path.exists(), f"strictly preserved path was deleted: {path}"
    for standard_dir in ("runs", "summaries", "diffs"):
        assert (tmp_path / "trials" / standard_dir).is_dir()

    # 3. With --clean-cache and --clean-rust-target: clears optional targets while keeping protected assets
    deep = subprocess.run(
        [str(script), "--clean-cache", "--clean-rust-target", "--skip-docker"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert deep.returncode == 0
    for path in optional_garbage:
        assert not path.exists(), f"expected optional target to be removed: {path}"
    for path in preserved:
        assert path.exists(), f"strictly preserved path was deleted on deep clean: {path}"


def test_cleanup_hl_sh_docker_dry_run_never_touches_volumes(tmp_path):
    script = REPO_ROOT / "cleanup_hl.sh"
    env = os.environ.copy()
    env["HL_REPO_ROOT"] = str(tmp_path)
    env["HL_PYTHON"] = sys.executable

    for extra_flag, expected_mode in [([], "containers"), (["--docker-conservative"], "conservative")]:
        proc = subprocess.run(
            [str(script), "--dry-run", *extra_flag],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert f"--mode {expected_mode}" in proc.stdout
        assert "--dry-run" in proc.stdout
        assert "would run:" not in proc.stdout
        assert "--execute" not in proc.stdout
        assert "--volumes" not in proc.stdout
        assert "volume rm" not in proc.stdout
        assert "volume prune" not in proc.stdout


# ---------------------------------------------------------------------------
# 5. Regression tests for deploy review round 1 & verifier findings
# ---------------------------------------------------------------------------


def test_regression_pre_argv_drops_campaign_only_flags_and_exits_zero(tmp_path):
    """Finding #18-1: campaign-loop-only flags must not break regression_check.py."""
    models_path = tmp_path / "models.yaml"
    _write_minimal_models_yaml(models_path)
    env_path = tmp_path / ".env"
    env_path.write_text("TEST_API_KEY=\n")
    dataset_dir = _write_task_catalog(tmp_path, count=3)

    # Direct run_campaign.py with all three campaign-only flags
    completed = subprocess.run(
        [
            sys.executable,
            "scripts/run_campaign.py",
            "--path",
            str(dataset_dir),
            "--task",
            "task-01",
            "--disable-patience",
            "--patience",
            "3",
            "--stability-run",
            "--codex-update",
            "--dry-run",
            "--models-config",
            str(models_path),
            "--env-file",
            str(env_path),
            "--memory-path",
            str(tmp_path / "trials"),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(completed.stdout)
    assert payload["min_free_disk_gb"] == 0.0
    pre_argv = payload["regression"]["pre"]["argv"]
    post_argv = payload["regression"]["post"]["argv"]
    assert pre_argv
    for forbidden in ("--disable-patience", "--patience", "--stability-run"):
        assert forbidden not in pre_argv
        assert forbidden not in post_argv

    reg_proc = subprocess.run(
        [*pre_argv, "--dry-run"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert reg_proc.returncode == 0, reg_proc.stderr

    # Exact regression.pre.argv emitted by run_hl.sh --dry-run must also exit 0
    hl_dry = _run_hl_dry_run(tmp_path / "hl", [])
    assert hl_dry.returncode == 0, hl_dry.stderr
    hl_payload = json.loads(hl_dry.stdout)
    hl_pre_argv = hl_payload["regression"]["pre"]["argv"]
    assert hl_pre_argv
    assert "--disable-patience" not in hl_pre_argv
    hl_reg = subprocess.run(
        [*hl_pre_argv, "--dry-run"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert hl_reg.returncode == 0, hl_reg.stderr


def test_run_hl_sh_exports_venv_bin_to_path_for_child_python(tmp_path):
    """Finding #18-2: child Python must resolve .venv/bin/harbor and .venv/bin/pytest via PATH."""
    fake_repo = tmp_path / "repo"
    venv_bin = fake_repo / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    (fake_repo / "config").mkdir(parents=True)
    (fake_repo / "config" / "models.yaml").write_text("roles: {}\n")
    (fake_repo / "scripts").mkdir(parents=True)

    # Create a real Python wrapper at .venv/bin/python plus fake harbor & pytest executables
    venv_py = venv_bin / "python"
    venv_py.write_text(f"#!/usr/bin/env bash\nexec {shutil.which(sys.executable) or sys.executable} \"$@\"\n")
    venv_py.chmod(0o755)
    fake_harbor = venv_bin / "harbor"
    fake_harbor.write_text("#!/bin/sh\nexit 0\n")
    fake_harbor.chmod(0o755)
    fake_pytest = venv_bin / "pytest"
    fake_pytest.write_text("#!/bin/sh\nexit 0\n")
    fake_pytest.chmod(0o755)

    (fake_repo / "scripts" / "run_campaign.py").write_text(
        "import json, os, shutil\n"
        "print(json.dumps({\n"
        "    'which_harbor': shutil.which('harbor'),\n"
        "    'which_pytest': shutil.which('pytest'),\n"
        "    'path_first': os.environ.get('PATH', '').split(':')[0],\n"
        "}))\n"
    )

    # Non-activated shell PATH without .venv/bin
    env = os.environ.copy()
    env.pop("HL_PYTHON", None)
    env["HL_REPO_ROOT"] = str(fake_repo)
    env["PATH"] = "/usr/local/bin:/usr/bin:/bin"

    proc = subprocess.run(
        [str(REPO_ROOT / "run_hl.sh"), "--dry-run"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(proc.stdout)
    assert info["which_harbor"] == str(fake_harbor)
    assert info["which_pytest"] == str(fake_pytest)
    assert info["path_first"] == str(venv_bin)


def test_run_hl_sh_config_preflight_only_recognizes_local_yaml(tmp_path):
    """Finding #18-5: run_hl.sh must check config/local.yaml (not config/local.yml)."""
    fake_repo = tmp_path / "repo"
    (fake_repo / "config").mkdir(parents=True)
    (fake_repo / "config" / "models.yaml").write_text("roles: {}\n")
    (fake_repo / "config" / "local.yml").write_text("roles: {}\n")
    (fake_repo / "scripts").mkdir(parents=True)
    (fake_repo / "scripts" / "run_campaign.py").write_text("print('{}')\n")

    env = os.environ.copy()
    env["HL_REPO_ROOT"] = str(fake_repo)
    env["HL_PYTHON"] = sys.executable

    only_yml = subprocess.run(
        [str(REPO_ROOT / "run_hl.sh"), "--dry-run"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "config/local.yaml not present; using config/models.yaml" in only_yml.stderr
    assert "using config/local.yaml" not in only_yml.stderr

    (fake_repo / "config" / "local.yaml").write_text("roles: {}\n")
    with_yaml = subprocess.run(
        [str(REPO_ROOT / "run_hl.sh"), "--dry-run"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Model config: using config/local.yaml" in with_yaml.stderr


@pytest.mark.parametrize(
    ("delivery_mode", "sig", "expected_rc"),
    [
        ("pid", signal.SIGTERM, 128 + signal.SIGTERM),
        ("pgid", signal.SIGINT, 128 + signal.SIGINT),
        ("pgid", signal.SIGTERM, 128 + signal.SIGTERM),
    ],
)
def test_run_hl_sh_signal_propagation_preserves_log_and_orders_cleanup(
    tmp_path, delivery_mode, sig, expected_rc
):
    """Finding #18-3: SIGTERM/SIGINT propagate cleanly, preserve final JSON log, no orphan."""
    import time

    fake_repo = tmp_path / f"repo_{delivery_mode}_{sig.name}"
    venv_bin = fake_repo / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    (fake_repo / "config").mkdir(parents=True)
    (fake_repo / "config" / "models.yaml").write_text("roles: {}\n")
    (fake_repo / "terminal-bench-tasks" / "terminal-bench" / "task-01").mkdir(parents=True)
    (fake_repo / ".env.local").write_text("TEST_API_KEY=dummy\n")
    (fake_repo / "scripts").mkdir(parents=True)

    # Fake preflight binaries (harbor, docker, codex) in .venv/bin
    for name in ("harbor", "docker", "codex"):
        exe = venv_bin / name
        exe.write_text("#!/bin/sh\nexit 0\n")
        exe.chmod(0o755)

    ready_file = fake_repo / "child_ready.txt"
    events_file = fake_repo / "events.log"
    child_pid_file = fake_repo / "child_pid.txt"

    # Fake run_campaign.py mimicking run_campaign.py's signal handler (restores prev handler on 1st signal!)
    (fake_repo / "scripts" / "run_campaign.py").write_text(
        "import json, os, signal, sys, time\n"
        "from pathlib import Path\n"
        f"ready = Path({str(ready_file)!r})\n"
        f"events = Path({str(events_file)!r})\n"
        f"pid_file = Path({str(child_pid_file)!r})\n"
        "pid_file.write_text(str(os.getpid()))\n"
        "caught = []\n"
        "prev = {}\n"
        "class Interrupt(BaseException):\n"
        "    def __init__(self, s): self.s = s\n"
        "def handler(signum, _frame):\n"
        "    caught.append(signum)\n"
        "    for s, p in list(prev.items()):\n"
        "        signal.signal(s, p)\n"
        "    prev.clear()\n"
        "    raise Interrupt(signum)\n"
        "for s in (signal.SIGTERM, signal.SIGINT):\n"
        "    prev[s] = signal.getsignal(s)\n"
        "    signal.signal(s, handler)\n"
        "ready.write_text('ready')\n"
        "try:\n"
        "    time.sleep(30)\n"
        "except Interrupt as exc:\n"
        "    time.sleep(0.25)\n"
        "    with events.open('a') as f:\n"
        "        f.write('campaign_exiting\\n')\n"
        "    report = {'stopped_reason': f'signal {exc.s}', 'caught': caught, 'final_json': True}\n"
        "    print(json.dumps(report, indent=2), flush=True)\n"
        "    sys.exit(128 + exc.s)\n"
    )

    # Fake docker_cleanup.py recording when cleanup runs
    (fake_repo / "scripts" / "docker_cleanup.py").write_text(
        "from pathlib import Path\n"
        f"with Path({str(events_file)!r}).open('a') as f:\n"
        "    f.write('docker_cleanup_ran\\n')\n"
    )

    env = os.environ.copy()
    env["HL_REPO_ROOT"] = str(fake_repo)
    env["HL_PYTHON"] = sys.executable
    env["PATH"] = f"{venv_bin}:/usr/local/bin:/usr/bin:/bin"

    proc = subprocess.Popen(
        [
            str(REPO_ROOT / "run_hl.sh"),
            "--no-codex-update",
            "--campaign-id",
            "sig-test",
        ],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )

    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline and not ready_file.exists():
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=2)
            pytest.fail(f"run_hl.sh exited early rc={proc.returncode}: out={out!r} err={err!r}")
        time.sleep(0.05)
    assert ready_file.exists(), "child run_campaign.py did not start in time"
    child_pid = int(child_pid_file.read_text().strip())

    if delivery_mode == "pid":
        os.kill(proc.pid, sig)
    else:
        os.killpg(proc.pid, sig)

    stdout, stderr = proc.communicate(timeout=15)
    assert proc.returncode == expected_rc, f"rc={proc.returncode}, stdout={stdout!r}, stderr={stderr!r}"

    # Child process must not be orphaned
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)

    # Final JSON report must be intact in BOTH stdout and LOG_FILE
    log_file = fake_repo / "trials" / "background_logs" / "sig-test.log"
    assert log_file.is_file()
    log_payload = json.loads(log_file.read_text())
    assert log_payload["final_json"] is True
    assert log_payload["caught"] == [int(sig)]
    stdout_payload = json.loads(stdout)
    assert stdout_payload == log_payload

    # docker_cleanup.py must have run strictly AFTER campaign exited
    events = events_file.read_text().splitlines()
    assert events == ["campaign_exiting", "docker_cleanup_ran"]


def test_harbor_runner_run_command_terminates_child_process_group_on_base_exception(
    tmp_path, monkeypatch
):
    """Finding #18-4: HarborRunner._run_command must not orphan child process groups on BaseException."""
    import time
    from bench.harbor import HarborRunner

    child_pid_file = tmp_path / "grandchild.pid"
    runner = HarborRunner(dataset_path=None)

    # Spawn a child that spawns a grandchild in the same session, then sleeps
    cmd = [
        sys.executable,
        "-c",
        (
            "import os, subprocess, sys, time\n"
            "from pathlib import Path\n"
            "gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            f"Path({str(child_pid_file)!r}).write_text(f'{{os.getpid()}} {{gc.pid}}')\n"
            "time.sleep(60)\n"
        ),
    ]

    orig_communicate = subprocess.Popen.communicate
    spawned: list[int] = []

    def interrupt_communicate(self, *args, **kwargs):
        spawned.append(self.pid)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not child_pid_file.exists():
            time.sleep(0.02)
        raise KeyboardInterrupt("simulated campaign signal")

    monkeypatch.setattr(subprocess.Popen, "communicate", interrupt_communicate)
    try:
        with pytest.raises(KeyboardInterrupt):
            runner._run_command(cmd)
    finally:
        monkeypatch.setattr(subprocess.Popen, "communicate", orig_communicate)

    assert spawned
    assert child_pid_file.exists()
    parent_pid, grandchild_pid = map(int, child_pid_file.read_text().split())
    assert parent_pid == spawned[0]

    # Wait briefly for OS reaping of the terminated process group
    for pid in (parent_pid, grandchild_pid):
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_codex_update_subprocess_cleanup_terminates_process_group_on_base_exception(
    tmp_path, monkeypatch
):
    """Finding #18-4: CodexUpdateEngine subprocess helper must clean child process group on BaseException."""
    import time
    from meta.codex_update import CodexUpdateEngine

    pid_file = tmp_path / "codex_child.pid"
    engine = CodexUpdateEngine(repo_root=tmp_path)

    shell_cmd = (
        f"{shutil.which(sys.executable) or sys.executable} -c "
        f"\"import os, time; from pathlib import Path; "
        f"Path({str(pid_file)!r}).write_text(str(os.getpid())); time.sleep(60)\""
    )

    orig_communicate = subprocess.Popen.communicate

    def interrupt_communicate(self, *args, **kwargs):
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not pid_file.exists():
            time.sleep(0.02)
        raise KeyboardInterrupt("simulated signal during codex validation")

    monkeypatch.setattr(subprocess.Popen, "communicate", interrupt_communicate)
    try:
        with pytest.raises(KeyboardInterrupt):
            engine._run_subprocess_with_cleanup(
                shell_cmd,
                cwd=tmp_path,
                env=os.environ.copy(),
                shell=True,
            )
    finally:
        monkeypatch.setattr(subprocess.Popen, "communicate", orig_communicate)

    assert pid_file.exists()
    grandchild_pid = int(pid_file.read_text().strip())
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        try:
            os.kill(grandchild_pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    with pytest.raises(ProcessLookupError):
        os.kill(grandchild_pid, 0)


def test_task_catalog_ignores_hidden_directories_like_dot_git(tmp_path):
    """Finding #12: TaskCatalog.from_terminal_bench_path must skip .git and other dot-dirs."""
    from bench.tasks import TaskCatalog

    dataset_dir = _write_task_catalog(tmp_path, count=2)
    (dataset_dir / ".git" / "objects").mkdir(parents=True)
    (dataset_dir / ".hidden-cache").mkdir(parents=True)

    catalog = TaskCatalog.from_terminal_bench_path(dataset_dir)
    assert catalog.list_task_ids() == ["task-01", "task-02"]
    assert ".git" not in catalog.tasks
    assert ".hidden-cache" not in catalog.tasks


# ---------------------------------------------------------------------------
# 6. Regression tests for deploy review round 2 findings (#25)
# ---------------------------------------------------------------------------


def _make_fake_run_hl_repo(root: Path, run_campaign_code: str) -> tuple[Path, dict[str, str]]:
    """Build an isolated fake repo root for end-to-end run_hl.sh execution tests."""
    venv_bin = root / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    (root / "config").mkdir(parents=True)
    (root / "config" / "models.yaml").write_text("roles: {}\n")
    (root / "terminal-bench-tasks" / "terminal-bench" / "task-01").mkdir(parents=True)
    (root / ".env.local").write_text("TEST_API_KEY=dummy\n")
    (root / "scripts").mkdir(parents=True)
    for name in ("harbor", "docker", "codex"):
        exe = venv_bin / name
        exe.write_text("#!/bin/sh\nexit 0\n")
        exe.chmod(0o755)
    (root / "scripts" / "run_campaign.py").write_text(run_campaign_code)
    (root / "scripts" / "docker_cleanup.py").write_text("import sys\nsys.exit(0)\n")

    env = os.environ.copy()
    env["HL_REPO_ROOT"] = str(root)
    env["HL_PYTHON"] = sys.executable
    env["PATH"] = f"{venv_bin}:/usr/local/bin:/usr/bin:/bin"
    return root, env


def _wait_pid_dead(pid: int, timeout: float = 5.0) -> None:
    import time

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_run_hl_sh_does_not_hang_on_open_stdin_pipe(tmp_path):
    """Finding #25-1: run_hl.sh must detach child stdin (</dev/null) so open stdin pipes never hang."""
    fake_repo, env = _make_fake_run_hl_repo(
        tmp_path / "repo_pipe",
        (
            "import json, sys\n"
            "data = sys.stdin.read()\n"
            "print(json.dumps({'stdin_eof': True, 'stdin_len': len(data)}), flush=True)\n"
        ),
    )

    r_fd, w_fd = os.pipe()
    proc: subprocess.Popen[str] | None = None
    try:
        proc = subprocess.Popen(
            [
                str(REPO_ROOT / "run_hl.sh"),
                "--no-codex-update",
                "--campaign-id",
                "open-pipe-test",
            ],
            cwd=REPO_ROOT,
            env=env,
            stdin=r_fd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        os.close(r_fd)
        r_fd = -1
        # Keep w_fd intentionally open while run_hl.sh runs: without </dev/null
        # the child's sys.stdin.read() would block forever waiting for EOF.
        stdout, stderr = proc.communicate(timeout=10)
        assert proc.returncode == 0, f"rc={proc.returncode}, out={stdout!r}, err={stderr!r}"
        payload = json.loads(stdout)
        assert payload == {"stdin_eof": True, "stdin_len": 0}
        log_file = fake_repo / "trials" / "background_logs" / "open-pipe-test.log"
        assert json.loads(log_file.read_text()) == payload
    finally:
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=5)
        if r_fd >= 0:
            os.close(r_fd)
        os.close(w_fd)


def test_run_hl_sh_does_not_freeze_with_sigttin_in_pty(tmp_path):
    """Finding #25-1: run_hl.sh under set -m in a controlling PTY must not stop child with SIGTTIN."""
    import pty
    import select
    import time

    fake_repo, env = _make_fake_run_hl_repo(
        tmp_path / "repo_pty",
        (
            "import json, sys\n"
            "data = sys.stdin.read(1)\n"
            "print(json.dumps({'stdin_eof': data == '', 'stdin_len': len(data)}), flush=True)\n"
        ),
    )

    master_fd, slave_fd = pty.openpty()
    proc: subprocess.Popen[bytes] | None = None
    chunks: list[bytes] = []
    try:
        # Acquire slave_fd as the controlling terminal of a new session before
        # exec'ing run_hl.sh so set -m places run_campaign.py in a background
        # PGID while run_hl.sh stays in the foreground PGID of the PTY.
        ctty_shim = (
            "import fcntl, os, sys, termios; "
            "os.setsid(); "
            "fcntl.ioctl(0, termios.TIOCSCTTY, 0); "
            "os.execv(sys.argv[1], sys.argv[1:])"
        )
        proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                ctty_shim,
                str(REPO_ROOT / "run_hl.sh"),
                "--no-codex-update",
                "--campaign-id",
                "pty-sigttin-test",
            ],
            cwd=REPO_ROOT,
            env=env,
            stdin=slave_fd,
            stdout=slave_fd,
            stderr=slave_fd,
            close_fds=True,
        )
        os.close(slave_fd)
        slave_fd = -1

        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            ready, _, _ = select.select([master_fd], [], [], 0.1)
            if ready:
                try:
                    chunk = os.read(master_fd, 4096)
                except OSError:
                    break
                if not chunk:
                    break
                chunks.append(chunk)
            if proc.poll() is not None:
                # Drain any remaining PTY bytes after process exit.
                while select.select([master_fd], [], [], 0.05)[0]:
                    try:
                        chunk = os.read(master_fd, 4096)
                    except OSError:
                        break
                    if not chunk:
                        break
                    chunks.append(chunk)
                break

        # PTY EOF can precede the child becoming waitable.
        try:
            proc.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pytest.fail(
                "run_hl.sh hung in controlling PTY (likely SIGTTIN freeze); "
                f"output={b''.join(chunks).decode(errors='replace')!r}"
            )
        assert proc.returncode == 0, b"".join(chunks).decode(errors="replace")
        log_file = fake_repo / "trials" / "background_logs" / "pty-sigttin-test.log"
        assert json.loads(log_file.read_text()) == {"stdin_eof": True, "stdin_len": 0}
    finally:
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
            proc.wait(timeout=5)
        if slave_fd >= 0:
            os.close(slave_fd)
        os.close(master_fd)


def test_codex_update_subprocess_passes_devnull_and_never_hangs_on_open_stdin_pipe(
    tmp_path, monkeypatch
):
    """Finding #25-1: CodexUpdateEngine._run_subprocess_with_cleanup must pass stdin=DEVNULL."""
    from meta.codex_update import CodexUpdateEngine

    engine = CodexUpdateEngine(repo_root=tmp_path)
    captured_kwargs: list[dict] = []
    real_popen = subprocess.Popen

    def spy_popen(*args, **kwargs):
        captured_kwargs.append(dict(kwargs))
        return real_popen(*args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", spy_popen)
    completed = engine._run_subprocess_with_cleanup(
        [sys.executable, "-c", "import sys; print(len(sys.stdin.read()))"],
        cwd=tmp_path,
        env=os.environ.copy(),
    )
    assert completed.returncode == 0
    assert completed.stdout.strip() == "0"
    assert captured_kwargs and captured_kwargs[0].get("stdin") == subprocess.DEVNULL

    # End-to-end probe with a live open stdin pipe whose write end stays open:
    # without stdin=subprocess.DEVNULL inside _run_subprocess_with_cleanup,
    # the inner child reading sys.stdin.read() would hang indefinitely.
    r_fd, w_fd = os.pipe()
    outer: subprocess.Popen[str] | None = None
    try:
        probe_code = (
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "from meta.codex_update import CodexUpdateEngine\n"
            f"engine = CodexUpdateEngine(repo_root=Path({str(tmp_path)!r}))\n"
            "res = engine._run_subprocess_with_cleanup(\n"
            "    [sys.executable, '-c', 'import sys; print(repr(sys.stdin.read()))'],\n"
            f"    cwd=Path({str(tmp_path)!r}),\n"
            "    env=os.environ.copy(),\n"
            ")\n"
            "print(json.dumps({'rc': res.returncode, 'stdout': res.stdout.strip()}))\n"
        )
        outer = real_popen(
            [sys.executable, "-c", probe_code],
            cwd=REPO_ROOT,
            stdin=r_fd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        os.close(r_fd)
        r_fd = -1
        stdout, stderr = outer.communicate(timeout=10)
        assert outer.returncode == 0, f"rc={outer.returncode}, out={stdout!r}, err={stderr!r}"
        assert json.loads(stdout) == {"rc": 0, "stdout": "''"}
    finally:
        if outer is not None and outer.poll() is None:
            try:
                os.killpg(outer.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            outer.wait(timeout=5)
        if r_fd >= 0:
            os.close(r_fd)
        os.close(w_fd)


def test_hl_loop_concurrent_harbor_terminates_active_process_trees_on_base_exception(tmp_path):
    """Finding #25-3: HLLoop with concurrency=2 terminates active Harbor trees before draining."""
    import threading
    import time

    from bench.harbor import HarborRunner
    from hl.loop import HLLoop
    from hl.memory import FileSystemMemory
    from scripts.run_campaign import HarborLoopRunner, _CampaignSignalInterrupt

    pid_dir = tmp_path / "pids"
    pid_dir.mkdir()
    dataset_dir = _write_task_catalog(tmp_path, count=3)

    # Fake harbor CLI:
    # - task-01 finishes immediately with a valid Harbor result.json (score=1.0)
    # - task-02 & task-03 spawn a sleeping grandchild in the same session and sleep 60s
    fake_harbor = tmp_path / "fake_harbor.py"
    fake_harbor.write_text(
        f"#!{sys.executable}\n"
        "import json, os, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "argv = sys.argv[1:]\n"
        "task = argv[argv.index('--include-task-name') + 1]\n"
        "job_name = argv[argv.index('--job-name') + 1]\n"
        "jobs_dir = Path(argv[argv.index('--jobs-dir') + 1])\n"
        f"pid_dir = Path({str(pid_dir)!r})\n"
        "if task == 'task-01':\n"
        "    trial_dir = jobs_dir / job_name / f'{task}__1'\n"
        "    trial_dir.mkdir(parents=True, exist_ok=True)\n"
        "    (trial_dir / 'result.json').write_text(json.dumps({\n"
        "        'task_name': task,\n"
        "        'verifier_result': {'rewards': {'reward': 1.0}},\n"
        "    }))\n"
        "    sys.exit(0)\n"
        "gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "(pid_dir / f'{task}.pid').write_text(f'{os.getpid()} {gc.pid}')\n"
        "time.sleep(60)\n"
    )
    fake_harbor.chmod(0o755)

    harbor = HarborRunner(
        harbor_bin=str(fake_harbor),
        dataset_path=str(dataset_dir),
        jobs_dir=tmp_path / "jobs",
        output_dir=tmp_path / "trials" / "runs",
        default_network_hardened_environment=False,
    )
    runner = HarborLoopRunner(
        harbor=harbor,
        agent_config={"agent": "hl-worker", "model": "test-model"},
        timeout_audit=60,
        jobs_dir=str(tmp_path / "jobs"),
    )
    loop = HLLoop(
        memory=FileSystemMemory(base_path=str(tmp_path / "trials")),
        goal_store=GoalStore(tmp_path / "goal.json"),
    )

    recorded: list[str] = []
    previous_sigterm = signal.getsignal(signal.SIGTERM)
    signal_sent = threading.Event()

    def _raise_campaign_interrupt(signum, _frame):
        raise _CampaignSignalInterrupt(signum, signal.Signals(signum).name)

    def _trigger_sigterm_once_both_active():
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if (pid_dir / "task-02.pid").exists() and (pid_dir / "task-03.pid").exists():
                signal_sent.set()
                os.kill(os.getpid(), signal.SIGTERM)
                return
            time.sleep(0.05)

    signal.signal(signal.SIGTERM, _raise_campaign_interrupt)
    trigger_thread = threading.Thread(target=_trigger_sigterm_once_both_active, daemon=True)
    trigger_thread.start()
    started = time.monotonic()
    try:
        with pytest.raises(_CampaignSignalInterrupt):
            loop.run_iteration(
                tasks=["task-01", "task-02", "task-03"],
                task_instructions={"task-01": "", "task-02": "", "task-03": ""},
                task_contexts={
                    "task-01": {"task_id": "task-01"},
                    "task-02": {"task_id": "task-02"},
                    "task-03": {"task_id": "task-03"},
                },
                agent_runner=runner,
                task_concurrency=2,
                on_trial_recorded=lambda **kwargs: recorded.append(kwargs["trial"].task_id),
            )
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)
        trigger_thread.join(timeout=2)

    elapsed = time.monotonic() - started
    assert signal_sent.is_set(), "both concurrent Harbor tasks should have started"
    assert elapsed < 10.0, f"interrupted -j 2 iteration took too long ({elapsed:.2f}s)"

    # Already-completed task-01 is preserved; killed task-02 & task-03 are NOT falsely recorded.
    assert recorded == ["task-01"]
    assert len(harbor._active_processes) == 0

    # Both concurrent Harbor children and their grandchildren must be dead (zero orphans).
    for task_name in ("task-02", "task-03"):
        parent_pid, grandchild_pid = map(int, (pid_dir / f"{task_name}.pid").read_text().split())
        _wait_pid_dead(parent_pid)
        _wait_pid_dead(grandchild_pid)


def test_run_campaign_concurrent_j2_sigterm_terminates_harbor_trees_and_exits_143(tmp_path):
    """Finding #25-3 end-to-end: run_campaign.py -j 2 cleanly terminates Harbor trees on SIGTERM."""
    import time

    models_path = tmp_path / "models.yaml"
    _write_minimal_models_yaml(models_path)
    env_path = tmp_path / ".env"
    env_path.write_text("TEST_API_KEY=dummy-test-value\n")
    dataset_dir = _write_task_catalog(tmp_path, count=2)
    pid_dir = tmp_path / "pids"
    pid_dir.mkdir()

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_harbor = fake_bin / "harbor"
    fake_harbor.write_text(
        f"#!{sys.executable}\n"
        "import os, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "argv = sys.argv[1:]\n"
        "task = argv[argv.index('--include-task-name') + 1]\n"
        f"pid_dir = Path({str(pid_dir)!r})\n"
        "gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "(pid_dir / f'{task}.pid').write_text(f'{os.getpid()} {gc.pid}')\n"
        "time.sleep(60)\n"
    )
    fake_harbor.chmod(0o755)

    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"

    proc = subprocess.Popen(
        [
            sys.executable,
            "scripts/run_campaign.py",
            "--path",
            str(dataset_dir),
            "--tasks",
            "task-01,task-02",
            "--round-task-concurrency",
            "2",
            "--campaign-id",
            "j2-sigterm-test",
            "--docker-memory",
            "512m",
            "--docker-memory-swap",
            "512m",
            "--models-config",
            str(models_path),
            "--env-file",
            str(env_path),
            "--memory-path",
            str(tmp_path / "trials"),
            "--jobs-dir",
            str(tmp_path / "jobs"),
            "--skip-network-preflight",
            "--regression-lane",
            "none",
            "--min-free-disk-gb",
            "0",
        ],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if (pid_dir / "task-01.pid").exists() and (pid_dir / "task-02.pid").exists():
                break
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=2)
                pytest.fail(f"run_campaign.py exited early rc={proc.returncode}: out={out!r} err={err!r}")
            time.sleep(0.05)
        assert (pid_dir / "task-01.pid").exists() and (pid_dir / "task-02.pid").exists()

        started_stop = time.monotonic()
        os.kill(proc.pid, signal.SIGTERM)
        stdout, stderr = proc.communicate(timeout=15)
        stop_elapsed = time.monotonic() - started_stop

        assert proc.returncode == 128 + signal.SIGTERM, (
            f"rc={proc.returncode}, out={stdout!r}, err={stderr!r}"
        )
        assert stop_elapsed < 10.0, f"SIGTERM shutdown blocked for {stop_elapsed:.2f}s"
        report = json.loads(stdout)
        assert report["stopped_reason"] == "external cancellation (signal SIGTERM)"

        for task_name in ("task-01", "task-02"):
            parent_pid, grandchild_pid = map(
                int, (pid_dir / f"{task_name}.pid").read_text().split()
            )
            _wait_pid_dead(parent_pid)
            _wait_pid_dead(grandchild_pid)
    finally:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=5)


# ---------------------------------------------------------------------------
# 7. Regression tests for deploy review round 3 findings (#33)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("task_concurrency", [1, 2])
def test_regression_check_sigterm_terminates_harbor_child_process_groups(
    tmp_path, task_concurrency
):
    """Finding #33-2: SIGTERM to regression_check.py must terminate start_new_session Harbor children."""
    import time

    from hl.memory import FileSystemMemory
    from hl.model_scope import model_scope_from_config
    from hl.types import RegressionSnapshot

    models_path = tmp_path / "models.yaml"
    _write_minimal_models_yaml(models_path)
    env_path = tmp_path / ".env"
    env_path.write_text("TEST_API_KEY=dummy-test-value\n")
    dataset_dir = _write_task_catalog(tmp_path, count=2)
    memory_path = tmp_path / "trials"
    memory = FileSystemMemory(base_path=str(memory_path))
    scope = model_scope_from_config(
        {
            "provider": "openai_compatible",
            "base_url": "http://127.0.0.1:8000/v1",
            "model": "test-model",
            "reasoning_effort": "none",
            "max_output_tokens": None,
        }
    )
    for task_id in ("task-01", "task-02"):
        memory.save_regression(
            task_id,
            RegressionSnapshot(
                task_id=task_id,
                harness_version="0.1.0",
                validation_status="stable",
                model_scope=scope,
            ),
        )

    pid_dir = tmp_path / "pids"
    pid_dir.mkdir()
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_harbor = fake_bin / "harbor"
    fake_harbor.write_text(
        f"#!{sys.executable}\n"
        "import os, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "argv = sys.argv[1:]\n"
        "task = argv[argv.index('--include-task-name') + 1]\n"
        f"pid_dir = Path({str(pid_dir)!r})\n"
        "gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "(pid_dir / f'{task}.pid').write_text(f'{os.getpid()} {gc.pid} {os.getpgid(0)}')\n"
        "time.sleep(60)\n"
    )
    fake_harbor.chmod(0o755)

    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"

    proc = subprocess.Popen(
        [
            sys.executable,
            "scripts/regression_check.py",
            "--docker-memory",
            "512m",
            "--docker-memory-swap",
            "512m",
            "--path",
            str(dataset_dir),
            "--memory-path",
            str(memory_path),
            "--jobs-dir",
            str(tmp_path / "jobs"),
            "--models-config",
            str(models_path),
            "--env-file",
            str(env_path),
            "--lane",
            "smoke",
            "--task-concurrency",
            str(task_concurrency),
        ],
        cwd=REPO_ROOT,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    started_pid_files: list[Path] = []
    try:
        expected_tasks = ["task-01"] if task_concurrency == 1 else ["task-01", "task-02"]
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if all((pid_dir / f"{task}.pid").exists() for task in expected_tasks):
                break
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=2)
                pytest.fail(
                    f"regression_check.py exited early rc={proc.returncode}: out={out!r} err={err!r}"
                )
            time.sleep(0.05)
        for task in expected_tasks:
            pf = pid_dir / f"{task}.pid"
            assert pf.exists(), f"fake harbor did not start for {task}"
            started_pid_files.append(pf)

        started_stop = time.monotonic()
        os.killpg(proc.pid, signal.SIGTERM)
        stdout, stderr = proc.communicate(timeout=15)
        stop_elapsed = time.monotonic() - started_stop

        assert proc.returncode == 128 + signal.SIGTERM, (
            f"rc={proc.returncode}, out={stdout!r}, err={stderr!r}"
        )
        assert stop_elapsed < 10.0, f"SIGTERM shutdown blocked for {stop_elapsed:.2f}s"

        for pf in started_pid_files:
            harbor_pid, grandchild_pid, harbor_pgid = map(int, pf.read_text().split())
            # Harbor runs in its own session/process group distinct from regression_check.py
            assert harbor_pgid != proc.pid
            _wait_pid_dead(harbor_pid)
            _wait_pid_dead(grandchild_pid)
    finally:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=5)
        for pf in list(pid_dir.glob("*.pid")):
            parts = pf.read_text().split()
            if len(parts) >= 3:
                try:
                    os.killpg(int(parts[2]), signal.SIGKILL)
                except ProcessLookupError:
                    pass


def test_run_campaign_terminate_process_tree_waits_after_sigkill_and_closes_streams():
    """Finding #33-2 polish: _terminate_process_tree reaps after SIGKILL and closes stdout/stderr."""
    import time

    ready_file_code = (
        "import signal, sys, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "print('ready', flush=True); "
        "time.sleep(60)"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", ready_file_code],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        assert proc.stdout is not None
        assert proc.stderr is not None
        assert proc.stdout.readline().strip() == "ready"

        orig_wait = proc.wait
        wait_timeouts: list[float | None] = []

        def fast_timeout_first_wait(timeout=None):
            wait_timeouts.append(timeout)
            if len(wait_timeouts) == 1 and timeout == 20:
                raise subprocess.TimeoutExpired(proc.args, timeout)
            return orig_wait(timeout=timeout)

        proc.wait = fast_timeout_first_wait  # type: ignore[method-assign]
        started = time.monotonic()
        run_campaign._terminate_process_tree(proc)
        elapsed = time.monotonic() - started

        assert elapsed < 5.0
        assert wait_timeouts == [20, 5]
        assert proc.poll() == -signal.SIGKILL
        assert proc.stdout.closed is True
        assert proc.stderr.closed is True
        _wait_pid_dead(proc.pid)
    finally:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=5)


def test_cleanup_hl_sh_dry_run_does_not_claim_removal_of_dirs_with_tracked_files(tmp_path):
    """Finding #33-3: cleanup_hl.sh --dry-run must not print 'would remove dir' for dirs holding git-tracked files."""
    script = REPO_ROOT / "cleanup_hl.sh"
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)

    tracked_direct = tmp_path / "trials" / "runs" / "saved" / "README.md"
    tracked_direct.parent.mkdir(parents=True)
    tracked_direct.write_text("keep me\n")

    tracked_nested = tmp_path / "trials" / "runs" / "deep" / "nested" / "keep.txt"
    tracked_nested.parent.mkdir(parents=True)
    tracked_nested.write_text("keep nested\n")

    subprocess.run(
        [
            "git",
            "add",
            "trials/runs/saved/README.md",
            "trials/runs/deep/nested/keep.txt",
        ],
        cwd=tmp_path,
        check=True,
    )
    subprocess.run(["git", "commit", "-q", "-m", "track files under trials/runs"], cwd=tmp_path, check=True)

    untracked_sibling = tmp_path / "trials" / "runs" / "saved" / "scratch" / "junk.json"
    untracked_sibling.parent.mkdir(parents=True)
    untracked_sibling.write_text("{}\n")

    untracked_dir = tmp_path / "trials" / "runs" / "ephemeral" / "result.json"
    untracked_dir.parent.mkdir(parents=True)
    untracked_dir.write_text("{}\n")

    env = os.environ.copy()
    env["HL_REPO_ROOT"] = str(tmp_path)
    env["HL_PYTHON"] = sys.executable

    dry = subprocess.run(
        [str(script), "--dry-run", "--skip-docker"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert f"[cleanup_hl] preserving git-tracked file: {tracked_direct}" in dry.stdout
    assert f"[cleanup_hl] preserving git-tracked file: {tracked_nested}" in dry.stdout
    assert f"[dry-run] would remove dir: {tmp_path / 'trials' / 'runs' / 'saved'}\n" not in dry.stdout
    assert f"[dry-run] would remove dir: {tmp_path / 'trials' / 'runs' / 'deep'}\n" not in dry.stdout
    assert f"[dry-run] would remove dir: {tmp_path / 'trials' / 'runs' / 'deep' / 'nested'}\n" not in dry.stdout
    assert f"[dry-run] would remove dir: {tmp_path / 'trials' / 'runs' / 'saved' / 'scratch'}" in dry.stdout
    assert f"[dry-run] would remove dir: {tmp_path / 'trials' / 'runs' / 'ephemeral'}" in dry.stdout

    # Verify live execution matches the dry-run prediction 1-to-1
    live = subprocess.run(
        [str(script), "--skip-docker"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert live.returncode == 0
    assert tracked_direct.exists()
    assert tracked_nested.exists()
    assert not (tmp_path / "trials" / "runs" / "saved" / "scratch").exists()
    assert not (tmp_path / "trials" / "runs" / "ephemeral").exists()


def test_run_hl_sh_does_not_hoist_harbor_dir_when_resolved_from_path(tmp_path):
    """Finding #33-4: run_hl.sh must keep HARBOR_BIN_DIR in place (force_front=0) when harbor comes from PATH."""
    fake_repo = tmp_path / "repo"
    (fake_repo / "config").mkdir(parents=True)
    (fake_repo / "config" / "models.yaml").write_text("roles: {}\n")
    (fake_repo / "scripts").mkdir(parents=True)
    (fake_repo / "scripts" / "run_campaign.py").write_text(
        "import json, os, shutil\n"
        "print(json.dumps({\n"
        "    'path_entries': os.environ.get('PATH', '').split(':'),\n"
        "    'which_harbor': shutil.which('harbor'),\n"
        "    'which_tool': shutil.which('custom_override_tool'),\n"
        "}))\n"
    )

    py_bin = tmp_path / "py_bin"
    py_bin.mkdir()
    py_wrapper = py_bin / "python"
    py_wrapper.write_text(f"#!/usr/bin/env bash\nexec {sys.executable} \"$@\"\n")
    py_wrapper.chmod(0o755)

    override_bin = tmp_path / "override_bin"
    override_bin.mkdir()
    override_tool = override_bin / "custom_override_tool"
    override_tool.write_text("#!/bin/sh\nexit 0\n")
    override_tool.chmod(0o755)

    system_bin = tmp_path / "system_bin"
    system_bin.mkdir()
    path_harbor = system_bin / "harbor"
    path_harbor.write_text("#!/bin/sh\nexit 0\n")
    path_harbor.chmod(0o755)
    shadowed_tool = system_bin / "custom_override_tool"
    shadowed_tool.write_text("#!/bin/sh\nexit 0\n")
    shadowed_tool.chmod(0o755)

    env = os.environ.copy()
    env["HL_REPO_ROOT"] = str(fake_repo)
    env["HL_PYTHON"] = str(py_wrapper)
    env["PATH"] = f"{override_bin}:{system_bin}:/usr/local/bin:/usr/bin:/bin"

    proc = subprocess.run(
        [str(REPO_ROOT / "run_hl.sh"), "--dry-run"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(proc.stdout)
    entries = info["path_entries"]
    assert info["which_harbor"] == str(path_harbor)
    assert info["which_tool"] == str(override_tool)
    assert entries.index(str(override_bin)) < entries.index(str(system_bin))

    # Also verify when BOTH python3 and harbor come from PATH (no HL_PYTHON, no .venv)
    env_from_path = os.environ.copy()
    env_from_path.pop("HL_PYTHON", None)
    env_from_path["HL_REPO_ROOT"] = str(fake_repo)
    env_from_path["PATH"] = f"{override_bin}:{system_bin}:/usr/local/bin:/usr/bin:/bin"
    proc_path = subprocess.run(
        [str(REPO_ROOT / "run_hl.sh"), "--dry-run"],
        cwd=REPO_ROOT,
        env=env_from_path,
        capture_output=True,
        text=True,
        check=True,
    )
    info_path = json.loads(proc_path.stdout)
    entries_path = info_path["path_entries"]
    assert info_path["which_harbor"] == str(path_harbor)
    assert info_path["which_tool"] == str(override_tool)
    assert entries_path.index(str(override_bin)) < entries_path.index(str(system_bin))

    # Contrast: when .venv/bin/harbor exists, .venv/bin IS hoisted ahead of override_bin
    venv_bin = fake_repo / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    venv_harbor = venv_bin / "harbor"
    venv_harbor.write_text("#!/bin/sh\nexit 0\n")
    venv_harbor.chmod(0o755)

    proc_venv = subprocess.run(
        [str(REPO_ROOT / "run_hl.sh"), "--dry-run"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    info_venv = json.loads(proc_venv.stdout)
    entries_venv = info_venv["path_entries"]
    assert info_venv["which_harbor"] == str(venv_harbor)
    assert entries_venv.index(str(venv_bin)) < entries_venv.index(str(override_bin))


def test_cli_rejects_negative_and_non_finite_min_free_disk_gb_while_allowing_zero(tmp_path):
    """Finding #39-2: negative and non-finite --min-free-disk-gb must fail CLI validation while 0 stays disabled."""
    models_path = tmp_path / "models.yaml"
    _write_minimal_models_yaml(models_path)
    env_path = tmp_path / ".env"
    env_path.write_text("TEST_API_KEY=\n")
    dataset_dir = _write_task_catalog(tmp_path, count=2)

    base_cmd = [
        sys.executable,
        "scripts/run_campaign.py",
        "--path",
        str(dataset_dir),
        "--task",
        "task-01",
        "--dry-run",
        "--models-config",
        str(models_path),
        "--env-file",
        str(env_path),
        "--memory-path",
        str(tmp_path / "trials"),
    ]

    for bad_value in ("-5", "-0.1", "nan", "inf", "-inf"):
        completed = subprocess.run(
            [*base_cmd, "--min-free-disk-gb", bad_value],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert completed.returncode == 2, (
            f"expected exit 2 for --min-free-disk-gb {bad_value}, got rc={completed.returncode}, "
            f"out={completed.stdout!r}, err={completed.stderr!r}"
        )
        assert "--min-free-disk-gb" in completed.stderr

    # Zero stays valid and explicitly disables the disk guardrail
    zero_ok = subprocess.run(
        [*base_cmd, "--min-free-disk-gb", "0"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert zero_ok.returncode == 0, f"stderr={zero_ok.stderr!r}"
    payload = json.loads(zero_ok.stdout)
    assert payload["min_free_disk_gb"] == 0.0

    # Negative HL_MIN_FREE_DISK_GB forwarded through run_hl.sh is also rejected
    hl_bad = _run_hl_dry_run(
        tmp_path / "hl_neg",
        [],
        extra_env={"HL_MIN_FREE_DISK_GB": "-5"},
    )
    assert hl_bad.returncode == 2
    assert "--min-free-disk-gb" in hl_bad.stderr


def test_parent_terminate_process_tree_exceeds_harbor_budget_and_reaps_nested_grandchild(
    monkeypatch, tmp_path
):
    """Finding #39-1: parent SIGTERM grace exceeds HarborRunner SIGTERM+SIGKILL budget so nested grandchildren are reaped."""
    import time

    from bench.harbor import HarborRunner
    from meta.codex_update import CodexUpdateEngine

    class _DummyStream:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    class _DummyProc:
        def __init__(self, pid: int) -> None:
            self.pid = pid
            self.args = ["dummy"]
            self.stdout = _DummyStream()
            self.stderr = _DummyStream()
            self.waits: list[float | None] = []

        def poll(self):
            return None

        def wait(self, timeout=None):
            self.waits.append(timeout)
            if len(self.waits) == 1:
                raise subprocess.TimeoutExpired(self.args, timeout)
            return -signal.SIGKILL

    recorded_signals: list[tuple[int, int]] = []
    probed_pgids: list[int] = []
    killed_pgids: set[int] = set()

    def _fake_killpg(pid: int, sig: int) -> None:
        if sig == 0:
            probed_pgids.append(pid)
            if pid in killed_pgids:
                raise ProcessLookupError
            return
        recorded_signals.append((pid, sig))
        if sig == signal.SIGKILL:
            killed_pgids.add(pid)

    with monkeypatch.context() as mp:
        mp.setattr(os, "killpg", _fake_killpg)

        harbor_proc = _DummyProc(1001)
        HarborRunner()._terminate_process_tree(harbor_proc)  # type: ignore[arg-type]

        campaign_proc = _DummyProc(1002)
        run_campaign._terminate_process_tree(campaign_proc)  # type: ignore[arg-type]

        codex_proc = _DummyProc(1003)
        CodexUpdateEngine._terminate_process_tree(codex_proc)  # type: ignore[arg-type]

    assert probed_pgids == [1001, 1002, 1003]

    assert len(harbor_proc.waits) == 2
    assert all(isinstance(t, (int, float)) and t > 0 for t in harbor_proc.waits)
    harbor_total_budget = sum(harbor_proc.waits)

    assert campaign_proc.waits == [20, 5]
    assert codex_proc.waits == [20, 5]
    assert campaign_proc.waits[0] > harbor_total_budget
    assert codex_proc.waits[0] > harbor_total_budget
    assert campaign_proc.stdout.closed is True
    assert campaign_proc.stderr.closed is True
    assert codex_proc.stdout.closed is True
    assert codex_proc.stderr.closed is True
    assert recorded_signals == [
        (1001, signal.SIGTERM),
        (1001, signal.SIGKILL),
        (1002, signal.SIGTERM),
        (1002, signal.SIGKILL),
        (1003, signal.SIGTERM),
        (1003, signal.SIGKILL),
    ]

    # Live nested process-tree test for both parent terminators:
    # Child (own session, modeling regression_check.py) spawns a SIGTERM-ignoring grandchild
    # in a separate session (modeling HarborRunner -> harbor), waits briefly on SIGTERM before
    # escalating to SIGKILL on the grandchild's process group, then exits 128 + SIGTERM.
    grandchild_code = (
        "import os, pathlib, signal, sys, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "pathlib.Path(sys.argv[1]).write_text(f'{os.getpid()} {os.getpgrp()}\\n'); "
        "time.sleep(60)"
    )
    child_code = (
        "import os, signal, subprocess, sys\n"
        "class _TermInterrupt(BaseException):\n"
        "    def __init__(self, signum):\n"
        "        self.signum = signum\n"
        "gc = subprocess.Popen(\n"
        "    [sys.executable, '-c', sys.argv[2], sys.argv[1]],\n"
        "    stdin=subprocess.DEVNULL,\n"
        "    start_new_session=True,\n"
        ")\n"
        "def _on_term(signum, frame):\n"
        "    raise _TermInterrupt(signum)\n"
        "signal.signal(signal.SIGTERM, _on_term)\n"
        "print('child_ready', flush=True)\n"
        "try:\n"
        "    gc.wait()\n"
        "except _TermInterrupt as exc:\n"
        "    try:\n"
        "        os.killpg(gc.pid, signal.SIGTERM)\n"
        "        gc.wait(timeout=0.5)\n"
        "    except (ProcessLookupError, subprocess.TimeoutExpired):\n"
        "        try:\n"
        "            os.killpg(gc.pid, signal.SIGKILL)\n"
        "        except ProcessLookupError:\n"
        "            pass\n"
        "        try:\n"
        "            gc.wait(timeout=5)\n"
        "        except subprocess.TimeoutExpired:\n"
        "            pass\n"
        "    sys.exit(128 + exc.signum)\n"
    )

    for label, terminator in (
        ("run_campaign", run_campaign._terminate_process_tree),
        ("codex_update", CodexUpdateEngine._terminate_process_tree),
    ):
        gc_pid_file = tmp_path / f"{label}_grandchild.pid"
        proc = subprocess.Popen(
            [sys.executable, "-c", child_code, str(gc_pid_file), grandchild_code],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        gc_pid: int | None = None
        gc_pgid: int | None = None
        try:
            assert proc.stdout is not None
            assert proc.stderr is not None
            assert proc.stdout.readline().strip() == "child_ready"

            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and not gc_pid_file.exists():
                time.sleep(0.05)
            assert gc_pid_file.exists(), f"{label}: grandchild did not start"
            gc_pid, gc_pgid = map(int, gc_pid_file.read_text().split())
            assert gc_pgid != proc.pid

            started = time.monotonic()
            terminator(proc)
            elapsed = time.monotonic() - started

            assert proc.returncode == 128 + signal.SIGTERM, (
                f"{label}: expected clean child exit {128 + signal.SIGTERM}, got {proc.returncode}"
            )
            assert elapsed < 5.0, f"{label}: took unexpectedly long ({elapsed:.2f}s)"
            assert proc.stdout.closed is True
            assert proc.stderr.closed is True
            _wait_pid_dead(proc.pid)
            _wait_pid_dead(gc_pid)
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=5)
            if gc_pgid is not None:
                try:
                    os.killpg(gc_pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


# ---------------------------------------------------------------------------
# 9. Regression tests for deploy review round 5 finding (#45-1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("label", ["codex_update", "run_campaign"])
def test_terminate_process_tree_waits_for_shell_child_sigterm_cleanup(tmp_path, label):
    """Finding #45-1: shell=True leader exit on SIGTERM must not return while child is still cleaning up."""
    import shlex
    import time

    from meta.codex_update import CodexUpdateEngine

    terminator = (
        CodexUpdateEngine._terminate_process_tree
        if label == "codex_update"
        else run_campaign._terminate_process_tree
    )
    pid_file = tmp_path / f"{label}_child.pid"
    done_marker = tmp_path / f"{label}_child.done"
    child_code = (
        "import os, pathlib, signal, sys, time\n"
        "def _on_term(signum, frame):\n"
        "    time.sleep(0.3)\n"
        "    pathlib.Path(sys.argv[2]).write_text('clean_exit\\n')\n"
        "    os._exit(0)\n"
        "signal.signal(signal.SIGTERM, _on_term)\n"
        "pathlib.Path(sys.argv[1]).write_text(f'{os.getpid()} {os.getpgrp()}\\n')\n"
        "time.sleep(60)\n"
    )
    # Trailing `; rc=$?; exit $rc` guarantees /bin/sh (dash or bash) stays the
    # process-group leader and forks python as a child in the same pgrp.
    shell_cmd = (
        f"{shlex.quote(sys.executable)} -c {shlex.quote(child_code)} "
        f"{shlex.quote(str(pid_file))} {shlex.quote(str(done_marker))}; rc=$?; exit $rc"
    )
    proc = subprocess.Popen(
        shell_cmd,
        shell=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    child_pid: int | None = None
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not pid_file.exists():
            time.sleep(0.02)
        assert pid_file.exists(), f"{label}: shell child did not start"
        child_pid, child_pgid = map(int, pid_file.read_text().split())
        assert child_pgid == proc.pid
        assert child_pid != proc.pid

        started = time.monotonic()
        terminator(proc)
        elapsed = time.monotonic() - started

        assert elapsed >= 0.25, (
            f"{label}: returned in {elapsed:.4f}s before child completed 0.3s SIGTERM cleanup"
        )
        assert elapsed < 5.0, f"{label}: waited unexpectedly long ({elapsed:.2f}s)"
        assert done_marker.exists(), f"{label}: child did not finish clean SIGTERM handler"
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)
        with pytest.raises(ProcessLookupError):
            os.killpg(proc.pid, 0)
        assert proc.stdout is not None and proc.stdout.closed is True
        assert proc.stderr is not None and proc.stderr.closed is True
    finally:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=5)
        if child_pid is not None:
            try:
                os.kill(child_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


@pytest.mark.parametrize("label", ["codex_update", "run_campaign"])
def test_terminate_process_tree_escalates_to_sigkill_for_sigign_shell_child(
    monkeypatch, tmp_path, label
):
    """Finding #45-1: shell=True leader exit on SIGTERM must escalate to SIGKILL for SIG_IGN pgrp children."""
    import shlex
    import time

    from meta.codex_update import CodexUpdateEngine

    if label == "codex_update":
        monkeypatch.setattr(CodexUpdateEngine, "_PROCESS_TREE_TERM_GRACE_SECONDS", 0.4)
        terminator = CodexUpdateEngine._terminate_process_tree
    else:
        monkeypatch.setattr(run_campaign, "_PROCESS_TREE_TERM_GRACE_SECONDS", 0.4)
        terminator = run_campaign._terminate_process_tree

    pid_file = tmp_path / f"{label}_sigign.pid"
    child_code = (
        "import os, pathlib, signal, sys, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "pathlib.Path(sys.argv[1]).write_text(f'{os.getpid()} {os.getpgrp()}\\n')\n"
        "time.sleep(60)\n"
    )
    shell_cmd = (
        f"{shlex.quote(sys.executable)} -c {shlex.quote(child_code)} "
        f"{shlex.quote(str(pid_file))}; rc=$?; exit $rc"
    )
    proc = subprocess.Popen(
        shell_cmd,
        shell=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    child_pid: int | None = None
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not pid_file.exists():
            time.sleep(0.02)
        assert pid_file.exists(), f"{label}: SIG_IGN shell child did not start"
        child_pid, child_pgid = map(int, pid_file.read_text().split())
        assert child_pgid == proc.pid
        assert child_pid != proc.pid

        started = time.monotonic()
        terminator(proc)
        elapsed = time.monotonic() - started

        assert elapsed >= 0.35, (
            f"{label}: returned too early ({elapsed:.4f}s) before 0.4s grace escalation"
        )
        assert elapsed < 3.0, f"{label}: SIGKILL escalation took too long ({elapsed:.2f}s)"
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)
        with pytest.raises(ProcessLookupError):
            os.killpg(proc.pid, 0)
        assert proc.stdout is not None and proc.stdout.closed is True
        assert proc.stderr is not None and proc.stderr.closed is True
    finally:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=5)
        if child_pid is not None:
            try:
                os.kill(child_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_harbor_terminate_active_processes_sigkills_sigign_grandchild_and_unblocks_communicate(
    monkeypatch, tmp_path
):
    """Finding #45-1: HarborRunner.terminate_active_processes SIGKILLs SIG_IGN pgrp grandchildren and unblocks communicate()."""
    import threading
    import time

    from bench.harbor import HarborCancelledError, HarborRunner

    monkeypatch.setattr(HarborRunner, "_PROCESS_TREE_TERM_GRACE_SECONDS", 0.4)
    runner = HarborRunner()

    gc_code = (
        "import os, pathlib, signal, sys, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "pathlib.Path(sys.argv[1]).write_text(f'{os.getpid()} {os.getpgrp()}\\n')\n"
        "time.sleep(60)\n"
    )
    # Worker 1: leader sleeps 60s (exits in ~1ms on SIGTERM) while same-pgrp grandchild
    # holds stdout open and ignores SIGTERM.
    leader_sleep_code = (
        "import subprocess, sys, time\n"
        "subprocess.Popen([sys.executable, '-c', sys.argv[2], sys.argv[1]])\n"
        "time.sleep(60)\n"
    )
    # Worker 2: leader exits immediately (becomes zombie while communicate() stays blocked
    # on stdout) while same-pgrp grandchild holds stdout open and ignores SIGTERM.
    leader_exit_code = (
        "import subprocess, sys\n"
        "subprocess.Popen([sys.executable, '-c', sys.argv[2], sys.argv[1]])\n"
    )

    pid_files = [tmp_path / "gc_1.pid", tmp_path / "gc_2.pid"]
    leader_codes = [leader_sleep_code, leader_exit_code]
    results: list[list[BaseException]] = [[], []]
    threads: list[threading.Thread] = []
    gc_pids: list[int] = []
    gc_pgids: list[int] = []

    def _worker(idx: int, code: str, pid_file: Path) -> None:
        try:
            runner._run_command([sys.executable, "-c", code, str(pid_file), gc_code])
        except BaseException as exc:  # noqa: BLE001
            results[idx].append(exc)

    try:
        for idx, (code, pf) in enumerate(zip(leader_codes, pid_files)):
            th = threading.Thread(target=_worker, args=(idx, code, pf), daemon=True)
            th.start()
            threads.append(th)

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not all(pf.exists() for pf in pid_files):
            time.sleep(0.02)
        assert all(pf.exists() for pf in pid_files), "grandchildren did not start"
        for pf in pid_files:
            pid, pgid = map(int, pf.read_text().split())
            gc_pids.append(pid)
            gc_pgids.append(pgid)

        # Give Worker 2's leader a brief moment to become a zombie before cancellation.
        time.sleep(0.1)
        assert all(th.is_alive() for th in threads), "workers should still be blocked in communicate()"

        started = time.monotonic()
        terminated = runner.terminate_active_processes()
        elapsed = time.monotonic() - started

        assert terminated == 2
        assert elapsed >= 0.35, f"returned too early ({elapsed:.4f}s) before 0.4s grace escalation"
        assert elapsed < 3.0, f"concurrent -j 2 termination took too long ({elapsed:.2f}s)"

        for gc_pid, gc_pgid in zip(gc_pids, gc_pgids):
            with pytest.raises(ProcessLookupError):
                os.kill(gc_pid, 0)
            with pytest.raises(ProcessLookupError):
                os.killpg(gc_pgid, 0)

        for th in threads:
            th.join(timeout=3.0)
            assert not th.is_alive(), "worker thread deadlocked in process.communicate()"

        for idx, bucket in enumerate(results):
            assert len(bucket) == 1, f"worker {idx}: expected HarborCancelledError, got {bucket!r}"
            assert isinstance(bucket[0], HarborCancelledError), (
                f"worker {idx}: unexpected exception {bucket[0]!r}"
            )
        assert len(runner._active_processes) == 0
    finally:
        for gc_pgid in gc_pgids:
            try:
                os.killpg(gc_pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for gc_pid in gc_pids:
            try:
                os.kill(gc_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for th in threads:
            th.join(timeout=2.0)


def test_terminate_process_tree_handles_permission_error_gracefully(monkeypatch):
    """Finding #45-1: PermissionError from os.killpg must not crash or hang any terminator."""
    from bench.harbor import HarborRunner
    from meta.codex_update import CodexUpdateEngine

    class _Stream:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    class _Proc:
        def __init__(self, pid: int, *, timeout_first: bool = False) -> None:
            self.pid = pid
            self.args = ["dummy"]
            self.returncode = None
            self.stdout = _Stream()
            self.stderr = _Stream()
            self._timeout_first = timeout_first
            self.wait_calls = 0

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            self.wait_calls += 1
            if self._timeout_first and self.wait_calls == 1:
                raise subprocess.TimeoutExpired(self.args, timeout)
            self.returncode = -15
            return self.returncode

    for mode in ("on_term", "on_probe", "on_kill"):
        def _killpg(pid: int, sig: int, _mode: str = mode) -> None:
            if _mode == "on_term" and sig == signal.SIGTERM:
                raise PermissionError("EPERM on SIGTERM")
            if _mode == "on_probe" and sig == 0:
                raise PermissionError("EPERM on probe")
            if _mode == "on_kill" and sig == signal.SIGKILL:
                raise PermissionError("EPERM on SIGKILL")

        with monkeypatch.context() as mp:
            mp.setattr(os, "killpg", _killpg)
            timeout_first = mode == "on_kill"

            hp = _Proc(2001, timeout_first=timeout_first)
            HarborRunner()._terminate_process_tree(hp)  # type: ignore[arg-type]

            cp = _Proc(2002, timeout_first=timeout_first)
            run_campaign._terminate_process_tree(cp)  # type: ignore[arg-type]
            assert cp.stdout.closed is True
            assert cp.stderr.closed is True

            ep = _Proc(2003, timeout_first=timeout_first)
            CodexUpdateEngine._terminate_process_tree(ep)  # type: ignore[arg-type]
            assert ep.stdout.closed is True
            assert ep.stderr.closed is True



