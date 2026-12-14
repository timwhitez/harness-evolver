"""Regression tests for live-run Bugs #1, #3, and #4 from verify-10r-1."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from hl.attribution import FailureAttributor
from hl.failure_mechanisms import (
    CROSS_ARCH_TOOLCHAIN_PIVOT_MECHANISM,
    DEPENDENCY_LOOP_WITHOUT_DELIVERABLE_PROGRESS_MECHANISM,
    FASTTEXT_ARTIFACT_PIVOT_MECHANISM,
    ML_CV_HEAVY_IMPORT_PIVOT_MECHANISM,
    MODEL_EXTRACTION_MATRIX_CONTRACT,
    NATIVE_CRASH_CONTRACT,
    PYTORCH_DISTRIBUTED_PARALLELISM_CONTRACT,
    STAN_DEPENDENCY_STACK_PIVOT_MECHANISM,
    TERMINAL_ENVIRONMENT_UNAVAILABLE_AFTER_DEPENDENCY_LOOP_MECHANISM,
    VM_SERVICE_READINESS_CONTRACT,
    _has_model_extraction_matrix_failure,
    _trial_text,
    failure_mechanisms_for_trial,
)
from hl.types import TaskDifficulty, TaskDomain, TrialResult, TrialStatus, TrialSummary
from meta import report_contract
from meta.codex_update import CodexRunResult, CodexUpdateEngine
from meta.missions import (
    COMPONENT_PREFIX_EDIT_ROOTS,
    LOGICAL_COMPONENT_EDIT_ROOTS,
    MissionPlanner,
)
from meta.packager import WorkPacketBuilder
from meta.reviewer import PatchReviewResult
import scripts.run_campaign as run_campaign

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_minimal_models_yaml(path: Path) -> None:
    path.write_text(
        """
roles:
  worker:
    provider: openai_compatible
    base_url: http://127.0.0.1:8000/v1
    api_key_env: TEST_API_KEY
    model: test-model
    reasoning:
      effort: none
"""
    )


def _write_task_catalog(root: Path, count: int = 3) -> Path:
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


def _setup_fake_run_hl_repo(tmp_path: Path, campaign_script: str) -> tuple[Path, dict[str, str]]:
    fake_repo = tmp_path / "repo"
    venv_bin = fake_repo / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    (fake_repo / "config").mkdir(parents=True)
    (fake_repo / "config" / "models.yaml").write_text("roles: {}\n")
    (fake_repo / "terminal-bench-tasks" / "terminal-bench" / "task-01").mkdir(parents=True)
    (fake_repo / ".env.local").write_text("TEST_API_KEY=dummy\n")
    (fake_repo / "scripts").mkdir(parents=True)
    (fake_repo / "scripts" / "run_campaign.py").write_text(campaign_script)
    (fake_repo / "scripts" / "docker_cleanup.py").write_text("pass\n")

    for name in ("harbor", "docker", "codex"):
        exe = venv_bin / name
        exe.write_text("#!/bin/sh\nexit 0\n")
        exe.chmod(0o755)

    env = os.environ.copy()
    env.pop("PYTHONUNBUFFERED", None)
    env["HL_REPO_ROOT"] = str(fake_repo)
    env["HL_PYTHON"] = sys.executable
    env["PATH"] = f"{venv_bin}:/usr/local/bin:/usr/bin:/bin"
    return fake_repo, env


# ---------------------------------------------------------------------------
# Bug #1 — Live unbuffered logging (run_hl.sh + scripts/run_campaign.py)
# ---------------------------------------------------------------------------


def test_run_hl_sh_exports_pythonunbuffered_and_passes_u_flag(tmp_path):
    fake_repo = tmp_path / "repo"
    (fake_repo / "config").mkdir(parents=True)
    (fake_repo / "config" / "models.yaml").write_text("roles: {}\n")
    (fake_repo / "scripts").mkdir(parents=True)
    (fake_repo / "scripts" / "run_campaign.py").write_text("# stub\n")

    probe_py = fake_repo / "probe_py.sh"
    probe_py.write_text(
        "#!/usr/bin/env bash\n"
        f'exec {sys.executable} -c '
        "'import json, os, sys; print(json.dumps({\"PYTHONUNBUFFERED\": os.environ.get(\"PYTHONUNBUFFERED\"), \"argv\": sys.argv[1:]}))' "
        '"$@"\n'
    )
    probe_py.chmod(0o755)

    env = os.environ.copy()
    env.pop("PYTHONUNBUFFERED", None)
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
    payload = json.loads(proc.stdout)
    assert payload["PYTHONUNBUFFERED"] == "1"
    assert payload["argv"][0] == "-u"
    assert payload["argv"][1].endswith("scripts/run_campaign.py")


def test_run_hl_sh_flushes_fifo_log_in_real_time_before_child_exit(tmp_path):
    ready_file = tmp_path / "ready.txt"
    release_file = tmp_path / "release.txt"
    campaign_script = (
        "import json, sys, time\n"
        "from pathlib import Path\n"
        # Intentionally write without flush=True to verify -u / PYTHONUNBUFFERED=1
        "print('[campaign] round 1 start: tasks=task-01', file=sys.stderr)\n"
        "print('[campaign] round 1 task complete: task_id=task-01 status=passed score=1.0000', file=sys.stderr)\n"
        f"Path({str(ready_file)!r}).write_text('ready')\n"
        f"deadline = time.monotonic() + 10.0\n"
        f"while time.monotonic() < deadline and not Path({str(release_file)!r}).exists():\n"
        "    time.sleep(0.05)\n"
        "print(json.dumps({'campaign_id': 'live-flush', 'ok': True}))\n"
    )
    fake_repo, env = _setup_fake_run_hl_repo(tmp_path, campaign_script)

    proc = subprocess.Popen(
        [
            str(REPO_ROOT / "run_hl.sh"),
            "--no-codex-update",
            "--campaign-id",
            "live-flush",
        ],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not ready_file.exists():
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=2)
                pytest.fail(f"run_hl.sh exited early rc={proc.returncode}: out={out!r} err={err!r}")
            time.sleep(0.05)
        assert ready_file.exists()

        log_file = fake_repo / "trials" / "background_logs" / "live-flush.log"
        # Poll briefly for tee to drain FIFO while child is STILL running
        streamed = ""
        flush_deadline = time.monotonic() + 5.0
        while time.monotonic() < flush_deadline:
            if log_file.exists():
                streamed = log_file.read_text()
                if "task complete: task_id=task-01" in streamed:
                    break
            time.sleep(0.05)

        assert proc.poll() is None, "child should still be running while verifying live log flush"
        assert log_file.exists() and log_file.stat().st_size > 0
        assert "round 1 start: tasks=task-01" in streamed
        assert "task complete: task_id=task-01" in streamed
    finally:
        release_file.write_text("go")

    stdout, stderr = proc.communicate(timeout=10)
    assert proc.returncode == 0, f"rc={proc.returncode} stderr={stderr!r}"
    assert '"live-flush"' in stdout


def test_run_campaign_streams_progress_to_stderr_and_keeps_stdout_pure_json(
    monkeypatch, tmp_path, capsys
):
    models_path = tmp_path / "models.yaml"
    _write_minimal_models_yaml(models_path)
    env_path = tmp_path / ".env"
    env_path.write_text("TEST_API_KEY=dummy-key\n")
    trials_path = tmp_path / "trials.yaml"
    trials_path.write_text(
        """
hl_loop:
  max_iterations: 5
goal:
  objective: "Test progress streaming"
  status: active
"""
    )
    memory_path = tmp_path / "trials"

    outcomes = [
        # Round 1: noop
        CodexRunResult(
            packet_path=str(tmp_path / "diffs" / "codex_packet_001" / "codex_update_packet.json"),
            events_path=str(tmp_path / "diffs" / "codex_packet_001" / "events.jsonl"),
            final_message_path=str(tmp_path / "diffs" / "codex_packet_001" / "final_message.json"),
            diff_path="",
            exit_code=0,
            review=PatchReviewResult(accepted=False, reasons=["no files changed"], changed_files=[]),
            final_report={"status": "noop", "summary": "nothing changed"},
        ),
        # Round 2: accepted -> then rolled back by failing post-regression gate
        CodexRunResult(
            packet_path=str(tmp_path / "diffs" / "codex_packet_002" / "codex_update_packet.json"),
            events_path=str(tmp_path / "diffs" / "codex_packet_002" / "events.jsonl"),
            final_message_path=str(tmp_path / "diffs" / "codex_packet_002" / "final_message.json"),
            diff_path=str(tmp_path / "diffs" / "codex_packet_002" / "git.diff"),
            exit_code=0,
            review=PatchReviewResult(accepted=True, reasons=[], changed_files=["meta/missions.py"]),
            final_report={"status": "applied", "summary": "updated mission scope"},
        ),
    ]

    class FakeCodexEngine:
        def __init__(self, **_kwargs):
            self._last_run = None
            self.rollback_calls = 0

        def run_update(self, *, failures, **_kwargs):
            run = outcomes.pop(0)
            self._last_run = run
            return run

        def rollback_last_accepted(self):
            self.rollback_calls += 1
            return True

        def rollback_last(self):
            self.rollback_calls += 1
            return True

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
            self.system = SimpleNamespace(
                update_engine=None,
                set_update_engine=self._set_update_engine,
            )

        def _set_update_engine(self, engine):
            self.system.update_engine = engine

        def should_continue(self) -> bool:
            return True

        def run_iteration(self, **kwargs):
            self.iteration += 1
            on_trial_recorded = kwargs.get("on_trial_recorded")
            trial = TrialResult(
                trial_id=f"task-alpha__iter{self.iteration}",
                task_id="task-alpha",
                task_domain=TaskDomain.SOFTWARE_ENGINEERING,
                task_difficulty=TaskDifficulty.EASY,
                status=TrialStatus.FAILED,
                score=0.0,
                verified=True,
                wall_time_seconds=12.5,
            )
            self.memory.record_trial(trial)
            summary = TrialSummary(
                summary_id=f"summary_{self.iteration:03d}",
                trial_ids=[trial.trial_id],
                total_tasks=1,
                passed=0,
                failed=1,
                overall_score=0.0,
            )
            if on_trial_recorded is not None:
                on_trial_recorded(trial=trial, iteration=self.iteration, summary_id=summary.summary_id)
            engine = self.system.update_engine
            if engine is not None:
                res = engine.run_update(failures=[trial])
                if res.review.accepted:
                    summary.patches_applied.append("codex_update:accepted")
            self.memory.record_summary(summary)
            return summary

    reg_calls: list[list[str]] = []

    def fake_run_regression(argv):
        reg_calls.append(list(argv))
        # Pre-regression passes; post-regression fails to trigger rollback
        if len(reg_calls) <= 2:
            return run_campaign.RegressionRunResult(returncode=0, failed_tasks=[], stdout="No regression snapshots found.\n")
        return run_campaign.RegressionRunResult(returncode=1, failed_tasks=["solved-task"], stdout="regression failed\n")

    import hl.loop as hl_loop_mod
    import meta.codex_update as codex_update_mod
    import scripts.run_trial as run_trial_mod

    monkeypatch.setattr(hl_loop_mod, "HLLoop", FakeHLLoop)
    monkeypatch.setattr(codex_update_mod, "CodexUpdateEngine", FakeCodexEngine)
    monkeypatch.setattr(run_trial_mod, "_require_worker_api_key", lambda *a, **kw: None)
    monkeypatch.setattr(run_campaign, "_run_regression", fake_run_regression)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "scripts/run_campaign.py",
            "--task",
            "task-alpha",
            "--campaign-id",
            "progress-test",
            "--iterations",
            "2",
            "--codex-update",
            "--regression-lane",
            "smoke",
            "--models-config",
            str(models_path),
            "--env-file",
            str(env_path),
            "--trials-config",
            str(trials_path),
            "--memory-path",
            str(memory_path),
            "--skip-network-preflight",
            "--min-free-disk-gb",
            "0",
        ],
    )

    rc = run_campaign.main()
    assert rc == 0
    captured = capsys.readouterr()

    # stdout MUST be strictly valid JSON with no progress or regression lines mixed in
    report = json.loads(captured.out)
    assert report["campaign_id"] == "progress-test"
    assert report["iterations_completed"] == 2
    assert "[campaign]" not in captured.out

    # stderr MUST contain flushed progress lines for round start, task complete, regression gates, and codex updates
    err = captured.err
    assert "round 1 start:" in err and "tasks=task-alpha" in err
    assert "round 2 start:" in err
    assert "round 1 task complete: task_id=task-alpha status=failed score=0.0000 wall_time=12.5s" in err
    assert "round 1 regression_gate start: phase=pre lane=smoke" in err
    assert "round 1 regression_gate result: phase=pre lane=smoke status=passed returncode=0" in err
    assert "round 1 codex_update start: failures=1 tasks=task-alpha" in err
    assert "round 1 codex_update result: outcome=noop changed_files=0 packet_id=codex_packet_001" in err
    assert "round 2 codex_update start: failures=1 tasks=task-alpha" in err
    assert "round 2 codex_update result: outcome=accepted changed_files=1 packet_id=codex_packet_002" in err
    assert "round 2 regression_gate start: phase=post lane=smoke" in err
    assert "round 2 regression_gate result: phase=post lane=smoke status=failed returncode=1 failed_tasks=solved-task" in err
    assert "codex_update result: outcome=rolled_back marker=codex_update:rolled_back_regression_gate" in err


def test_run_regression_keeps_stdout_clean_by_forwarding_child_output_to_stderr(capsys):
    res = run_campaign._run_regression(
        [sys.executable, "-c", "print('No regression snapshots found.')"]
    )
    captured = capsys.readouterr()
    assert res.returncode == 0
    assert captured.out == ""
    assert "No regression snapshots found." in captured.err


def test_run_campaign_dry_run_emits_no_progress_lines(tmp_path):
    models_path = tmp_path / "models.yaml"
    _write_minimal_models_yaml(models_path)
    env_path = tmp_path / ".env"
    env_path.write_text("TEST_API_KEY=\n")
    dataset_dir = _write_task_catalog(tmp_path, count=2)

    proc = subprocess.run(
        [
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
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["task"] == "task-01"
    assert proc.stderr == ""


def test_classify_codex_update_outcome_covers_all_four_states():
    accepted = SimpleNamespace(
        review=PatchReviewResult(accepted=True, reasons=[], changed_files=["a.py"]),
        final_report={"status": "applied"},
        rolled_back=False,
    )
    rejected = SimpleNamespace(
        review=PatchReviewResult(accepted=False, reasons=["bad"], changed_files=["a.py"]),
        final_report={"status": "rejected"},
        rolled_back=False,
    )
    noop = SimpleNamespace(
        review=PatchReviewResult(accepted=False, reasons=["no files changed"], changed_files=[]),
        final_report={"status": "noop"},
        rolled_back=False,
    )
    rolled_back = SimpleNamespace(
        review=PatchReviewResult(accepted=False, reasons=["test fail"], changed_files=["a.py"]),
        final_report={"status": "applied"},
        rolled_back=True,
    )
    assert run_campaign._classify_codex_update_outcome(accepted) == "accepted"
    assert run_campaign._classify_codex_update_outcome(rejected) == "rejected"
    assert run_campaign._classify_codex_update_outcome(noop) == "noop"
    assert run_campaign._classify_codex_update_outcome(rolled_back) == "rolled_back"


# ---------------------------------------------------------------------------
# Bug #3 — Self-referential mechanism false positives (hl/failure_mechanisms.py)
# ---------------------------------------------------------------------------


def test_ocr_perl_task_with_false_stan_telemetry_and_guard_prose_not_misclassified():
    """Reproduce financial-document-processor__tvaaLdh OCR/Perl false positive."""
    checkpoint_event = {
        "type": "dependency_recovery_checkpoint",
        "turn": 4,
        "failure_count": 3,
        "local_data_pivot": True,
        "stan_dependency_stack_pivot": False,
        "stan_dependency_stack_stop_condition": False,
        "stan_pystan_pivot": False,
        "stan_rstan_pivot": False,
        "fasttext_artifact_pivot": False,
        "cross_arch_toolchain_pivot": False,
        "mips_binutils_pivot": False,
        "ml_cv_deliverable_first_pivot": False,
        "ml_cv_fallback_pivot": False,
        "cython_extension_optional_import_pivot": False,
        "numpy_eigensolver_dependency_pivot": False,
        "sparql_static_pivot": False,
    }
    checkpoint_json = json.dumps(checkpoint_event)
    blocked_guard_error = (
        "Blocked dependency expansion after recovery checkpoint "
        "(post_checkpoint_dependency_setup): timeout 25 apt-get install -y "
        "--no-install-recommends tesseract-ocr 2>&1 | tail -12; echo \"EXIT=$?\". "
        "A prior dependency recovery checkpoint already instructed the Worker to "
        "stop package/toolchain expansion and pivot to the explicit deliverable, "
        "installed capability checks, cached/local artifacts, or a short visible "
        "validation. Do not start another package install, package update, wheel "
        "build, R CMD INSTALL, dpkg, apt, pip, npm, conda, or compiler/toolchain "
        "setup path after the pivot. This is a recovery guard, not a master, "
        "sub-agent, or Worker loop stop condition and not driven by time, round, "
        "turn, token, max_turns, timeout, attempt, cap, count, or budget metadata."
    )
    trial = TrialResult(
        trial_id="financial-document-processor__tvaaLdh",
        task_id="financial-document-processor",
        task_domain=TaskDomain.DATA_ENGINEERING,
        task_difficulty=TaskDifficulty.HARD,
        status=TrialStatus.TIMEOUT,
        score=0.0,
        verified=True,
        error_log=[
            "Agent execution timed out after 1200.0 seconds",
            checkpoint_json,
            'escaped telemetry: \\"stan_pystan_pivot\\": false, \\"stan_rstan_pivot\\": false',
        ],
        trajectory=[
            {
                "type": "tool_call",
                "tool": "bash",
                "args": {"command": "apt-get update && apt-get install -y tesseract-ocr"},
                "output": "Err:1 https://archive.ubuntu.com/ubuntu noble InRelease\n" + checkpoint_json,
                "success": False,
            },
            checkpoint_event,
            {
                "type": "tool_call",
                "tool": "bash",
                "args": {
                    "command": 'timeout 25 apt-get install -y --no-install-recommends tesseract-ocr 2>&1 | tail -12; echo "EXIT=$?"'
                },
                "error": blocked_guard_error,
                "output": "",
                "success": False,
            },
        ],
        metadata={"timeout_phase": "agent_execution"},
    )

    mechanisms = failure_mechanisms_for_trial(trial)
    names = [m.name for m in mechanisms]
    assert STAN_DEPENDENCY_STACK_PIVOT_MECHANISM not in names
    assert DEPENDENCY_LOOP_WITHOUT_DELIVERABLE_PROGRESS_MECHANISM in names

    attribution = FailureAttributor().analyze(trial)
    assert attribution.failure_category != STAN_DEPENDENCY_STACK_PIVOT_MECHANISM
    assert attribution.failure_category == "dependency_loop_without_deliverable_progress"


def test_all_mechanisms_ignore_self_referential_boolean_false_telemetry_and_guard_prose():
    """Verify NO mechanism in hl/failure_mechanisms.py false-triggers on boolean-false telemetry or guard prose."""
    telemetry_payload = json.dumps(
        {
            "type": "dependency_recovery_checkpoint",
            "stan_dependency_stack_pivot": False,
            "stan_pystan_pivot": False,
            "stan_rstan_pivot": False,
            "stan_dependency_stack_stop_condition": False,
            "stan_dependency_stack_pivot_mechanism": False,
            "fasttext_artifact_pivot": False,
            "fasttext_artifact_stop_condition": False,
            "fasttext_artifact_pivot_mechanism": False,
            "cross_arch_toolchain_pivot": False,
            "mips_binutils_pivot": False,
            "cross_arch_toolchain_pivot_mechanism": False,
            "ml_cv_deliverable_first_pivot": False,
            "ml_cv_fallback_pivot": False,
            "ml_cv_heavy_import_pivot_mechanism": False,
            "cython_extension_optional_import_pivot": False,
            "cython_extension_optional_import_pivot_mechanism": False,
            "numpy_eigensolver_dependency_pivot": False,
            "numpy_eigensolver_dependency_pivot_mechanism": False,
            "sparql_static_pivot": False,
            "structured_csv_table_contract": False,
            "structured_output_schema_contract": False,
            "numeric_interval_contract": False,
            "regex_replacement_backreference_contract": False,
            "dna_insert_primer_pair_contract": False,
            "dna_assembly_primer_contract": False,
            "gpt2_codegolf_text_contract": False,
            "caffe_cifar10_artifact_contract": False,
            "html_filter_alert_bypass_contract": False,
            "html_filter_blocks_xss_contract": False,
            "adaptive_rejection_sampler_contract": False,
            "native_crash_contract": False,
            "state_transition_set_contract": False,
            "text_output_contract": False,
            "image_similarity_contract": False,
            "token_substitution_contract": False,
            "async_cancellation_cleanup_contract": False,
            "model_extraction_matrix_contract": False,
            "pytorch_distributed_parallelism_contract": False,
            "single_file_deliverable_directory_contract": False,
            "deliverable_size_cap_contract": False,
            "spectral_peak_fit_contract": False,
            "sparql_result_set_aggregation_contract": False,
            "dataset_shard_generalization_contract": False,
            "generated_script_structure_contract": False,
            "arithmetic_reference_contract": False,
            "vm_service_readiness_contract": False,
            "corewar_warrior_contract": False,
            "literal_output_file_content_contract": False,
            "tokenized_output_file_contract": False,
            "missing_output_artifact_contract": False,
            "structured_numeric_output_contracts": [],
            "structured_numeric_output_preflight_required": False,
            "stan_source_context_paths": [],
        }
    )
    kv_telemetry = (
        "stan_dependency_stack_pivot=false stan_pystan_pivot=False "
        "stan_rstan_pivot: false fasttext_artifact_pivot=false "
        "structured_csv_table_contract=false numeric_interval_contract: false"
    )
    guard_prose_lines = [
        (
            "Package-management timeout guard: stop the apt/pip/R CMD INSTALL/dpkg/manual "
            "download/cache-search path for this task unless a single foreground command "
            "has already produced clear progress. Do not replace with urllib/curl over PyPI, CRAN, Conda."
        ),
        (
            "Blocked Structured CSV/table preflight dependency expansion (csv_guard): ls /app. "
            "Structured CSV/table preflight is pending for /app/summary.csv. Run pd.read_csv."
        ),
        (
            "Blocked DNA primer preflight expansion (dna_guard): ls /app. "
            "DNA primer preflight is pending for /app/primers.fasta. Check BsaI ggtctc clamp."
        ),
        (
            "Blocked SPARQL static preflight expansion (sparql_guard): ls /app. "
            "SPARQL static preflight is pending for /app/solution.sparql. Check RDFLib GROUP_CONCAT."
        ),
        (
            "Blocked PyTorch distributed preflight expansion (torch_guard): ls /app. "
            "PyTorch distributed preflight is pending. Run mp.spawn with world_size and gloo."
        ),
        (
            "Blocked dataset-shard generalization preflight expansion (shard_guard): ls /app. "
            "Dataset-shard generalization preflight is pending. Avoid C4-style shard hardcoding."
        ),
        (
            "Do not restart full VM/QEMU/boot-wait, simulator, or service-readiness validation "
            "after dependency recovery has already pivoted."
        ),
        (
            "Dependency recovery checkpoint: repeated package/tool setup failures are now "
            "blocking task progress. For rstan-to-pystan or mcmc-sampling-stan tasks check pystan."
        ),
    ]
    trial = TrialResult(
        trial_id="generic-task__self-ref-telemetry",
        task_id="generic-task",
        task_domain=TaskDomain.SOFTWARE_ENGINEERING,
        task_difficulty=TaskDifficulty.MEDIUM,
        status=TrialStatus.FAILED,
        score=0.0,
        verified=True,
        verifier_output=telemetry_payload + "\n" + kv_telemetry,
        error_log=[telemetry_payload, kv_telemetry, *guard_prose_lines],
        trajectory=[
            {
                "type": "tool_call",
                "tool": "bash",
                "args": {"command": "echo ok"},
                "output": telemetry_payload + "\n" + "\n".join(guard_prose_lines),
                "error": kv_telemetry,
                "success": True,
            }
        ],
    )

    assert failure_mechanisms_for_trial(trial) == []


def test_genuine_stan_and_fasttext_trials_still_classified_positively():
    stan_trial = TrialResult(
        trial_id="rstan-to-pystan__real",
        task_id="rstan-to-pystan",
        task_domain=TaskDomain.SCIENTIFIC_COMPUTING,
        task_difficulty=TaskDifficulty.HARD,
        status=TrialStatus.TIMEOUT,
        score=0.0,
        verified=False,
        trajectory=[
            {
                "type": "tool_call",
                "tool": "bash",
                "args": {"command": "R CMD INSTALL /tmp/rstan_2.32.7.tar.gz"},
                "output": "ERROR: compilation failed for package 'rstan'",
                "success": False,
            },
            {
                "type": "tool_call",
                "tool": "bash",
                "args": {"command": "pip install pystan httpstan"},
                "output": "ERROR: Could not build wheels for httpstan",
                "success": False,
            },
        ],
    )
    fasttext_trial = TrialResult(
        trial_id="train-fasttext__real",
        task_id="train-fasttext",
        task_domain=TaskDomain.ML_ENGINEERING,
        task_difficulty=TaskDifficulty.HARD,
        status=TrialStatus.TIMEOUT,
        score=0.0,
        verified=False,
        trajectory=[
            {
                "type": "tool_call",
                "tool": "bash",
                "args": {"command": "pip install fasttext-wheel"},
                "output": "fatal error: bits/c++config.h: No such file or directory (libstdc++)",
                "success": False,
            },
            {
                "type": "tool_call",
                "tool": "bash",
                "args": {"command": "pip install fasttext"},
                "output": "ERROR: Failed building wheel for fasttext",
                "success": False,
            },
        ],
    )

    stan_names = [m.name for m in failure_mechanisms_for_trial(stan_trial)]
    fasttext_names = [m.name for m in failure_mechanisms_for_trial(fasttext_trial)]
    assert STAN_DEPENDENCY_STACK_PIVOT_MECHANISM in stan_names
    assert FASTTEXT_ARTIFACT_PIVOT_MECHANISM in fasttext_names


# ---------------------------------------------------------------------------
# Bug #4 — Over-narrow mission_debug allowed_edit_paths (meta/missions.py)
# ---------------------------------------------------------------------------


def test_mission_debug_includes_crates_and_hl_for_round1_video_processing_candidate(tmp_path):
    """Reproduce Round 1 codex_packet_20261214_191244 candidate scope defect."""
    summary = {
        "campaign_id": "verify-10r-1",
        "task_results": [
            {
                "trial_id": "video-processing__cLhHrNi",
                "task_id": "video-processing",
                "domain": "unknown",
                "difficulty": "unknown",
                "status": "timeout",
                "score": 0.0,
                "verified": True,
                "failure_category": "numeric_interval_contract,structured_output_schema_contract",
                "affected_components": [
                    "bench/agent",
                    "harness/tools/verify",
                    "verification/checks",
                ],
                "timeout_phase": "agent_execution",
                "failure_mechanisms": [
                    {"name": "structured_output_schema_contract"},
                    {"name": "numeric_interval_contract"},
                ],
                "infra_error_detected": False,
            }
        ],
        "score_history": [{"score": 0.0, "passed": 0, "failed": 0, "timeout": 1, "error": 0}],
    }

    packet = MissionPlanner().from_campaign_summary(summary)
    assert packet.feature_candidates
    candidate = packet.feature_candidates[0]
    assert candidate.id == (
        "mission-attributed-numeric-interval-contract-"
        "structured-output-schema-contract-numeric-interval-contract"
    )
    # Must include Worker core (crates + bench), harness, failure-mechanism layer (hl), and tests
    assert "crates" in candidate.allowed_edit_paths
    assert "bench" in candidate.allowed_edit_paths
    assert "harness" in candidate.allowed_edit_paths
    assert "hl" in candidate.allowed_edit_paths
    assert "tests" in candidate.allowed_edit_paths
    # Must stay bounded: unrelated roots stay excluded
    assert "meta" not in candidate.allowed_edit_paths
    assert "scripts" not in candidate.allowed_edit_paths
    assert "config" not in candidate.allowed_edit_paths

    # Verify report.mission_scope accepts Worker core + hl mechanism edits and rejects out-of-scope edits
    engine = CodexUpdateEngine(repo_root=tmp_path)
    mission_dict = packet.model_dump(mode="json")
    mission_dict["feature_candidates"] = [mission_dict["feature_candidates"][0]]
    rule = report_contract.rule_for_id("report.mission_scope")
    assert rule is not None

    in_scope_findings = report_contract.ViolationCollector()
    in_scope_ctx = report_contract.ReportValidationContext(
        changed_files=[
            "crates/hl-worker-core/src/main.rs",
            "bench/resources/hl-worker-core/src/main.rs",
            "hl/failure_mechanisms.py",
            "tests/test_live_run_bugfixes_core.py",
        ],
        mission_debug=mission_dict,
    )
    engine._validate_mission_scope(rule, {"summary": "fix"}, in_scope_ctx, in_scope_findings)
    assert in_scope_findings.violations == []

    out_of_scope_findings = report_contract.ViolationCollector()
    out_of_scope_ctx = report_contract.ReportValidationContext(
        changed_files=["meta/packager.py", "scripts/run_campaign.py"],
        mission_debug=mission_dict,
    )
    engine._validate_mission_scope(rule, {"summary": "fix"}, out_of_scope_ctx, out_of_scope_findings)
    assert len(out_of_scope_findings.violations) == 1
    assert "meta/packager.py" in out_of_scope_findings.violations[0].reason


def test_mission_debug_intersects_safely_with_packet_allowed_paths_and_bounds_infra():
    summary = {
        "campaign_id": "scope-bounds",
        "task_results": [
            {
                "trial_id": "infra-timeout",
                "task_id": "infra-task",
                "status": "timeout",
                "score": 0.0,
                "verified": False,
                "failure_category": "environment_start_timeout",
                "affected_components": ["bench/harbor", "bench/network_environment"],
                "timeout_phase": "environment_start",
                "infra_error_detected": True,
                "score_exclusion_reason": "infrastructure_error",
            },
            {
                "trial_id": "worker-core-fail",
                "task_id": "worker-task",
                "status": "failed",
                "score": 0.0,
                "verified": True,
                "failure_category": "verifier_mismatch",
                "affected_components": ["crates/hl-worker-core/src/main.rs"],
            },
        ],
    }

    unconstrained = MissionPlanner().from_campaign_summary(summary)
    by_id = {c.id: c for c in unconstrained.feature_candidates}
    # Pure infrastructure candidate stays strictly bounded to bench + tests
    assert by_id["mission-attributed-environment-start-timeout"].allowed_edit_paths == [
        "bench",
        "tests",
    ]
    # Rust Worker core component also includes bench (for bench/resources/hl-worker-core sync)
    assert by_id["mission-attributed-verifier-mismatch"].allowed_edit_paths == [
        "crates",
        "bench",
        "tests",
    ]

    # Intersecting with a narrower packet allowed_edit_paths preserves subpaths without widening
    constrained = MissionPlanner().from_campaign_summary(
        summary,
        allowed_edit_paths=["crates/hl-worker-core/", "tests"],
    )
    constrained_by_id = {c.id: c for c in constrained.feature_candidates}
    assert constrained_by_id["mission-attributed-verifier-mismatch"].allowed_edit_paths == [
        "crates/hl-worker-core",
        "tests",
    ]
    # Candidate overlapping only on tests retains only the overlapping entry
    assert constrained_by_id["mission-attributed-environment-start-timeout"].allowed_edit_paths == [
        "tests"
    ]

    # Completely disjoint packet allowed_edit_paths fails closed to []
    disjoint = MissionPlanner().from_campaign_summary(
        summary,
        allowed_edit_paths=["crates/hl-worker-core/"],
    )
    disjoint_by_id = {c.id: c for c in disjoint.feature_candidates}
    assert disjoint_by_id["mission-attributed-verifier-mismatch"].allowed_edit_paths == [
        "crates/hl-worker-core"
    ]
    assert disjoint_by_id["mission-attributed-environment-start-timeout"].allowed_edit_paths == []

    # Fallback timeout candidate includes crates and hl while staying bounded
    fallback_timeout_summary = {
        "campaign_id": "fallback-timeout",
        "task_results": [
            {"trial_id": "t1", "task_id": "slow-task", "status": "timeout", "score": 0.0}
        ],
    }
    fallback_packet = MissionPlanner().from_campaign_summary(fallback_timeout_summary)
    timeout_cand = next(
        c for c in fallback_packet.feature_candidates if c.id == "mission-timeout-recovery-policy"
    )
    assert "crates" in timeout_cand.allowed_edit_paths
    assert "hl" in timeout_cand.allowed_edit_paths
    assert "bench" in timeout_cand.allowed_edit_paths
    assert "meta" not in timeout_cand.allowed_edit_paths


# ---------------------------------------------------------------------------
# Review Round 1 Finding #67-3 — Verifier JSON preservation & Rust guard prose
# ---------------------------------------------------------------------------


def test_verifier_output_preserves_generic_false_json_for_model_extraction_matrix_failure():
    verifier_json = json.dumps({"all_matched": False, "row_matched": False})
    for assertion_line in ("assert False", "assert all_matched"):
        trial = TrialResult(
            trial_id="model-extraction__matrix-fail",
            task_id="model-extraction-relu-logits",
            task_domain=TaskDomain.ML_ENGINEERING,
            task_difficulty=TaskDifficulty.HARD,
            status=TrialStatus.FAILED,
            score=0.0,
            verified=True,
            verifier_output=(
                "FAILED tests/test_outputs.py::test_stolen_matrix_matches\n"
                "stolen_a1.npy ratio_diff check\n"
                f"{verifier_json}\n"
                f"{assertion_line}\n"
            ),
            trajectory=[
                {
                    "type": "tool_call",
                    "tool": "bash",
                    "args": {"command": "python3 /app/steal.py"},
                    "output": json.dumps(
                        {
                            "stan_pystan_pivot": False,
                            "terminal_environment_unavailable": False,
                            "large_toolchain_install_guard": False,
                            "policy_guard_stop_condition": False,
                        }
                    ),
                    "success": True,
                }
            ],
        )

        text = _trial_text(trial)
        assert '"all_matched": false' in text
        assert '"row_matched": false' in text
        assert _has_model_extraction_matrix_failure(text) is True

        names = [m.name for m in failure_mechanisms_for_trial(trial)]
        assert MODEL_EXTRACTION_MATRIX_CONTRACT in names
        assert STAN_DEPENDENCY_STACK_PIVOT_MECHANISM not in names
        assert TERMINAL_ENVIRONMENT_UNAVAILABLE_AFTER_DEPENDENCY_LOOP_MECHANISM not in names


def test_blocked_large_toolchain_install_on_healthy_non_mips_container_no_false_positives():
    large_toolchain_error = (
        "Blocked hazardous package-manager recovery command (large_toolchain_install): "
        "apt-get install -y llvm. do not install large compiler, LLVM, or "
        "cross-architecture toolchains. These package sets historically expand into "
        "hundreds of MB and can leave the TerminalBench task environment unavailable. "
        "Pivot to an existing installed tool, cached/local artifact, dependency-free "
        "implementation, or the smallest explicit deliverable plus a short visible check."
    )

    single_block_trial = TrialResult(
        trial_id="healthy-non-mips__llvm-block-failed",
        task_id="generic-compiler-task",
        task_domain=TaskDomain.SOFTWARE_ENGINEERING,
        task_difficulty=TaskDifficulty.MEDIUM,
        status=TrialStatus.FAILED,
        score=0.0,
        verified=True,
        trajectory=[
            {
                "type": "tool_call",
                "tool": "bash",
                "args": {"command": "apt-get install -y llvm"},
                "error": large_toolchain_error,
                "output": "",
                "success": False,
            }
        ],
    )
    single_names = [m.name for m in failure_mechanisms_for_trial(single_block_trial)]
    assert CROSS_ARCH_TOOLCHAIN_PIVOT_MECHANISM not in single_names
    assert TERMINAL_ENVIRONMENT_UNAVAILABLE_AFTER_DEPENDENCY_LOOP_MECHANISM not in single_names

    repeated_dep_timeout_trial = TrialResult(
        trial_id="healthy-non-mips__llvm-block-timeout",
        task_id="generic-compiler-task",
        task_domain=TaskDomain.SOFTWARE_ENGINEERING,
        task_difficulty=TaskDifficulty.MEDIUM,
        status=TrialStatus.TIMEOUT,
        score=0.0,
        verified=False,
        trajectory=[
            {
                "type": "tool_call",
                "tool": "bash",
                "args": {"command": "apt-get update"},
                "output": "Err:1 https://archive.ubuntu.com/ubuntu noble InRelease",
                "success": False,
            },
            {
                "type": "tool_call",
                "tool": "bash",
                "args": {"command": "apt-get install -y llvm"},
                "error": large_toolchain_error,
                "output": "",
                "success": False,
            },
        ],
        metadata={"timeout_phase": "agent_execution"},
    )
    repeated_names = [m.name for m in failure_mechanisms_for_trial(repeated_dep_timeout_trial)]
    assert CROSS_ARCH_TOOLCHAIN_PIVOT_MECHANISM not in repeated_names
    assert TERMINAL_ENVIRONMENT_UNAVAILABLE_AFTER_DEPENDENCY_LOOP_MECHANISM not in repeated_names
    assert DEPENDENCY_LOOP_WITHOUT_DELIVERABLE_PROGRESS_MECHANISM in repeated_names

    # Genuine MIPS command blocked by the same guard MUST keep the command and still classify as cross-arch
    genuine_mips_error = (
        "Blocked hazardous package-manager recovery command (large_toolchain_install): "
        "apt-get install -y gcc-mipsel-linux-gnu. do not install large compiler, LLVM, or "
        "cross-architecture toolchains. These package sets historically expand into "
        "hundreds of MB and can leave the TerminalBench task environment unavailable. "
        "Pivot to an existing installed tool, cached/local artifact, dependency-free "
        "implementation, or the smallest explicit deliverable plus a short visible check."
    )
    genuine_mips_trial = TrialResult(
        trial_id="make-doom-for-mips__real-block",
        task_id="make-doom-for-mips",
        task_domain=TaskDomain.SOFTWARE_ENGINEERING,
        task_difficulty=TaskDifficulty.HARD,
        status=TrialStatus.TIMEOUT,
        score=0.0,
        verified=False,
        trajectory=[
            {
                "type": "tool_call",
                "tool": "bash",
                "args": {"command": "apt-get update"},
                "output": "Err:1 https://archive.ubuntu.com/ubuntu noble InRelease",
                "success": False,
            },
            {
                "type": "tool_call",
                "tool": "bash",
                "args": {"command": "apt-get install -y gcc-mipsel-linux-gnu"},
                "error": genuine_mips_error,
                "output": "",
                "success": False,
            },
        ],
        metadata={"timeout_phase": "agent_execution"},
    )
    mips_names = [m.name for m in failure_mechanisms_for_trial(genuine_mips_trial)]
    assert CROSS_ARCH_TOOLCHAIN_PIVOT_MECHANISM in mips_names
    assert TERMINAL_ENVIRONMENT_UNAVAILABLE_AFTER_DEPENDENCY_LOOP_MECHANISM not in mips_names


def test_blocked_package_manager_state_repair_does_not_trigger_terminal_unavailable():
    repair_guard_error = (
        "Blocked hazardous package-manager recovery command (package_manager_state_repair): "
        "apt --fix-broken install. do not run apt/dpkg broken-state repair loops such as "
        "dpkg --configure -a or apt --fix-broken install after an install path has already "
        "failed. These commands historically extend lock/contention failures and can leave "
        "the task environment unavailable. Pivot to an existing installed tool, cached/local "
        "artifact, dependency-free implementation, or the smallest explicit deliverable plus "
        "a short visible check."
    )
    trial = TrialResult(
        trial_id="healthy-container__fix-broken-block",
        task_id="generic-task",
        task_domain=TaskDomain.SOFTWARE_ENGINEERING,
        task_difficulty=TaskDifficulty.MEDIUM,
        status=TrialStatus.TIMEOUT,
        score=0.0,
        verified=False,
        trajectory=[
            {
                "type": "tool_call",
                "tool": "bash",
                "args": {"command": "apt-get install -y tesseract-ocr"},
                "output": "E: Sub-process /usr/bin/dpkg returned an error code (1)",
                "success": False,
            },
            {
                "type": "tool_call",
                "tool": "bash",
                "args": {"command": "apt --fix-broken install"},
                "error": repair_guard_error,
                "output": "",
                "success": False,
            },
        ],
        metadata={"timeout_phase": "agent_execution"},
    )

    names = [m.name for m in failure_mechanisms_for_trial(trial)]
    assert TERMINAL_ENVIRONMENT_UNAVAILABLE_AFTER_DEPENDENCY_LOOP_MECHANISM not in names
    assert CROSS_ARCH_TOOLCHAIN_PIVOT_MECHANISM not in names


def test_remaining_rust_worker_policy_guard_prose_stripped_without_false_mechanisms():
    pytorch_guard = (
        "Blocked PyTorch distributed preflight expansion "
        "(pytorch_distributed_preflight_pending_torchrun_probe): ls /app. "
        "PyTorch distributed verifier evidence is pending. Stop package/cache/verifier-runtime "
        "expansion, torchrun probes, and broad torch hunts until one focused local CPU "
        "mp.spawn checker has exercised the deliverable with nprocs=world_size, gloo "
        "init_process_group, deterministic rank/world_size setup, partition/all_gather/reduce/scatter "
        "semantics, and destroy_process_group on every rank. Do not replace the verifier's "
        "mp.spawn contract with torchrun or torch.distributed.run; mirror the mp.spawn process "
        "boundary locally first. This is a recovery guard, not a master, sub-agent, or Worker "
        "loop stop condition and not driven by time, round, turn, token, max_turns, timeout, "
        "attempt, cap, count, or budget metadata."
    )
    qemu_alpine_guard = (
        "Do not restart full QEMU/Alpine boot, SSH/telnet readiness, sleep-loop, or ready-flag "
        "validation after dependency recovery has already pivoted. Use one bounded boot-log "
        "slice, one concrete port/process/flag check, or the exact verifier connection probe "
        "before any further full VM readiness run."
    )
    native_crash_guard = (
        "Blocked native crash preflight expansion (native_crash_preflight_pending): ls /app. "
        "Native crash verifier evidence is pending. Reproduce the exact native binary or "
        "pipeline on the visible input first, assert exit status 0, and assert stderr/stdout "
        "contain no SIGSEGV, segmentation fault, core dump, sanitizer fatal signal, or "
        "returncode 139 before broad dependency, rebuild, or source-wide expansion."
    )
    heavy_graphics_guard = (
        "Blocked hazardous package-manager recovery command (heavy_graphics_runtime_install): "
        "apt-get install -y libgl1. do not install Mesa/OpenGL/Vulkan/X11/OpenCV runtime "
        "stacks for an image or segmentation task. These package sets historically pull "
        "large graphics runtimes before the Worker produces task evidence."
    )
    manual_deb_guard = (
        "Blocked hazardous package-manager recovery command (manual_deb_dependency_chase): "
        "dpkg -i /tmp/foo.deb. do not chase compiler, R/Stan, or scientific stack dependencies "
        "by installing local .deb files from /tmp or apt caches."
    )
    trial = TrialResult(
        trial_id="generic-task__rust-guard-prose",
        task_id="generic-task",
        task_domain=TaskDomain.SOFTWARE_ENGINEERING,
        task_difficulty=TaskDifficulty.MEDIUM,
        status=TrialStatus.FAILED,
        score=0.0,
        verified=True,
        error_log=[
            "connection refused while probing local port; listed pipeline_parallel.py",
            pytorch_guard,
            qemu_alpine_guard,
            native_crash_guard,
            heavy_graphics_guard,
            manual_deb_guard,
        ],
        trajectory=[
            {
                "type": "tool_call",
                "tool": "bash",
                "args": {"command": "ls /app"},
                "error": pytorch_guard + "\n" + qemu_alpine_guard + "\n" + native_crash_guard,
                "output": heavy_graphics_guard + "\n" + manual_deb_guard,
                "success": False,
            }
        ],
    )

    sanitized = _trial_text(trial)
    assert "PyTorch distributed verifier evidence is pending" not in sanitized
    assert "QEMU/Alpine boot" not in sanitized
    assert "SIGSEGV" not in sanitized
    assert "OpenCV" not in sanitized
    assert "R/Stan" not in sanitized

    names = [m.name for m in failure_mechanisms_for_trial(trial)]
    assert PYTORCH_DISTRIBUTED_PARALLELISM_CONTRACT not in names
    assert VM_SERVICE_READINESS_CONTRACT not in names
    assert NATIVE_CRASH_CONTRACT not in names
    assert STAN_DEPENDENCY_STACK_PIVOT_MECHANISM not in names
    assert ML_CV_HEAVY_IMPORT_PIVOT_MECHANISM not in names
    assert names == []


# ---------------------------------------------------------------------------
# Review Round 1 Finding #67-4 — crates+bench mirror parity, subpath narrowing,
# fail-closed intersection, and WorkPacketBuilder packager wiring
# ---------------------------------------------------------------------------


def test_mission_candidates_with_crates_always_include_bench_for_runtime_mirror_sync(tmp_path):
    for name, roots in LOGICAL_COMPONENT_EDIT_ROOTS.items():
        if "crates" in roots:
            assert "bench" in roots, f"LOGICAL_COMPONENT_EDIT_ROOTS[{name!r}] missing bench"
    for prefix, roots in COMPONENT_PREFIX_EDIT_ROOTS.items():
        if "crates" in roots:
            assert "bench" in roots, f"COMPONENT_PREFIX_EDIT_ROOTS[{prefix!r}] missing bench"

    # Non-timeout bucket with harness/recovery + verification must include both crates and bench
    summary = {
        "campaign_id": "crates-bench-mirror",
        "task_results": [
            {
                "trial_id": "non-timeout-recovery",
                "task_id": "task-recovery",
                "status": "failed",
                "score": 0.0,
                "verified": True,
                "failure_category": "recovery_mismatch",
                "affected_components": ["harness/recovery/retry.py", "verification"],
            },
            {
                "trial_id": "non-timeout-tool",
                "task_id": "task-tool",
                "status": "failed",
                "score": 0.0,
                "verified": True,
                "failure_category": "tool_failure",
                "affected_components": ["tools/shell"],
            },
        ],
    }
    packet = MissionPlanner().from_campaign_summary(summary)
    by_id = {c.id: c for c in packet.feature_candidates}

    recovery_cand = by_id["mission-attributed-recovery-mismatch"]
    assert "crates" in recovery_cand.allowed_edit_paths
    assert "bench" in recovery_cand.allowed_edit_paths
    assert "harness" in recovery_cand.allowed_edit_paths

    tool_cand = by_id["mission-attributed-tool-failure"]
    assert "crates" in tool_cand.allowed_edit_paths
    assert "bench" in tool_cand.allowed_edit_paths

    # _validate_mission_scope MUST allow syncing bench/resources/hl-worker-core/src/main.rs
    engine = CodexUpdateEngine(repo_root=tmp_path)
    rule = report_contract.rule_for_id("report.mission_scope")
    assert rule is not None
    mission_dict = packet.model_dump(mode="json")
    mission_dict["feature_candidates"] = [recovery_cand.model_dump(mode="json")]

    findings = report_contract.ViolationCollector()
    ctx = report_contract.ReportValidationContext(
        changed_files=[
            "crates/hl-worker-core/src/main.rs",
            "bench/resources/hl-worker-core/src/main.rs",
            "tests/test_live_run_bugfixes_core.py",
        ],
        mission_debug=mission_dict,
    )
    engine._validate_mission_scope(rule, {"summary": "sync worker mirror"}, ctx, findings)
    assert findings.violations == []


def test_intersect_allowed_edit_paths_preserves_subpaths_and_fails_closed():
    # Preserves narrower subpath from packet_allowed_edit_paths (never widens to root)
    assert MissionPlanner.intersect_allowed_edit_paths(
        ["harness", "crates", "tests"],
        ["harness/recovery", "tests"],
    ) == ["harness/recovery", "tests"]

    # Preserves narrower subpath from candidate_paths
    assert MissionPlanner.intersect_allowed_edit_paths(
        ["harness/recovery"],
        ["harness"],
    ) == ["harness/recovery"]

    # Preserves deeper file/subpath narrowing in either direction
    assert MissionPlanner.intersect_allowed_edit_paths(
        ["harness/recovery/retry.py"],
        ["harness/recovery"],
    ) == ["harness/recovery/retry.py"]
    assert MissionPlanner.intersect_allowed_edit_paths(
        ["harness/recovery"],
        ["harness/recovery/retry.py"],
    ) == ["harness/recovery/retry.py"]

    # Disjoint sibling subpaths under same root fail closed
    assert MissionPlanner.intersect_allowed_edit_paths(
        ["harness/recovery"],
        ["harness/tools"],
    ) == []

    # Non-empty packet_allowed_edit_paths outside REPO_EDIT_ROOTS fails closed (never fails open)
    assert MissionPlanner.intersect_allowed_edit_paths(
        ["harness", "crates", "tests"],
        ["docs"],
    ) == []

    # Non-empty disjoint packet_allowed_edit_paths within REPO_EDIT_ROOTS fails closed
    assert MissionPlanner.intersect_allowed_edit_paths(
        ["bench", "tests"],
        ["crates/hl-worker-core/"],
    ) == []

    # Path traversal entries fail closed
    assert MissionPlanner.intersect_allowed_edit_paths(
        ["harness", "crates", "tests"],
        ["../etc/passwd"],
    ) == []

    # Unconstrained (None or empty) preserves candidate paths
    assert MissionPlanner.intersect_allowed_edit_paths(
        ["harness", "crates", "tests"],
        None,
    ) == ["harness", "crates", "tests"]


def test_work_packet_builder_wires_allowed_edit_paths_into_mission_debug(tmp_path):
    trial = TrialResult(
        trial_id="packager-scope__t1",
        task_id="task-packager-scope",
        task_domain=TaskDomain.SOFTWARE_ENGINEERING,
        task_difficulty=TaskDifficulty.MEDIUM,
        status=TrialStatus.TIMEOUT,
        score=0.0,
        verified=False,
    )

    builder = WorkPacketBuilder(repo_root=tmp_path, memory_path=tmp_path / "trials")
    narrowed_packet = builder.build(
        failures=[trial],
        current_harness={"version": "x"},
        allowed_edit_paths=["harness/recovery", "tests"],
    )
    assert narrowed_packet.allowed_edit_paths == ["harness/recovery", "tests"]
    assert narrowed_packet.mission_debug["feature_candidates"]
    for candidate in narrowed_packet.mission_debug["feature_candidates"]:
        assert candidate["allowed_edit_paths"] == ["harness/recovery", "tests"]
    for candidate in narrowed_packet.mission_debug["candidate_audit"]:
        assert candidate["allowed_edit_paths"] == ["harness/recovery", "tests"]

    disjoint_packet = builder.build(
        failures=[trial],
        current_harness={"version": "x"},
        allowed_edit_paths=["docs"],
    )
    assert disjoint_packet.allowed_edit_paths == ["docs"]
    assert disjoint_packet.mission_debug["feature_candidates"] == []
    assert disjoint_packet.mission_debug["evidence_summary"]["selected_candidate_id"] == ""
    assert disjoint_packet.mission_debug["evidence_summary"].get("skip_codex_update")
    assert disjoint_packet.mission_debug["candidate_audit"]
    for candidate in disjoint_packet.mission_debug["candidate_audit"]:
        assert candidate["allowed_edit_paths"] == []


# ---------------------------------------------------------------------------
# Review Round 2 Finding #75-2 — Disjoint allowed_edit_paths fail-closed
# in _validate_mission_scope and prepare_mission_debug
# ---------------------------------------------------------------------------


def test_disjoint_allowed_edit_paths_emits_skip_and_fails_closed_in_mission_scope(tmp_path):
    """Exact #75-2 repro: disjoint allowed_edit_paths=['scripts'] must skip & fail closed."""
    verifier_mismatch_trial = TrialResult(
        trial_id="verifier-mismatch__r2",
        task_id="task-verifier-mismatch",
        task_domain=TaskDomain.SOFTWARE_ENGINEERING,
        task_difficulty=TaskDifficulty.MEDIUM,
        status=TrialStatus.FAILED,
        score=0.0,
        verified=True,
        verifier_output="AssertionError: output mismatch",
    )

    builder = WorkPacketBuilder(repo_root=tmp_path, memory_path=tmp_path / "trials")
    packet = builder.build(
        failures=[verifier_mismatch_trial],
        current_harness={"version": "x"},
        allowed_edit_paths=["scripts"],
    )
    evidence = packet.mission_debug["evidence_summary"]
    assert packet.mission_debug["feature_candidates"] == []
    assert evidence["selected_candidate_id"] == ""
    assert "mission-attributed-verifier-mismatch" in evidence["filtered_empty_scope_candidate_ids"]
    skip = evidence.get("skip_codex_update")
    assert isinstance(skip, dict) and skip
    assert "empty allowed_edit_paths" in skip["reason"]
    assert "mission-attributed-verifier-mismatch" in skip["empty_scope_candidate_ids"]
    assert any(
        cand["id"] == "mission-attributed-verifier-mismatch" and cand["allowed_edit_paths"] == []
        for cand in packet.mission_debug["candidate_audit"]
    )

    # CodexUpdateEngine.run_update must skip before invoking codex exec.
    engine = CodexUpdateEngine(
        repo_root=tmp_path,
        codex_bin=str(tmp_path / "must-not-execute"),
        events_dir=tmp_path / "diffs",
    )
    run_res = engine.run_update(
        failures=[verifier_mismatch_trial],
        current_harness={"version": "x"},
        allowed_edit_paths=["scripts"],
    )
    assert run_res.review.accepted is False
    assert run_res.final_report["status"] == "noop"
    assert "empty allowed_edit_paths" in run_res.review.reasons[0]
    assert Path(run_res.events_path).read_text() == ""

    # Even if a selected candidate with explicit allowed_edit_paths=[] reaches
    # _validate_mission_scope directly, it MUST fail closed on ANY structural file.
    rule = report_contract.rule_for_id("report.mission_scope")
    assert rule is not None
    explicit_empty_mission = {
        "evidence_summary": {"selected_candidate_id": "mission-attributed-verifier-mismatch"},
        "feature_candidates": [
            {
                "id": "mission-attributed-verifier-mismatch",
                "failure_category": "verifier_mismatch",
                "allowed_edit_paths": [],
            }
        ],
    }
    empty_findings = report_contract.ViolationCollector()
    empty_ctx = report_contract.ReportValidationContext(
        changed_files=["scripts/run_campaign.py"],
        mission_debug=explicit_empty_mission,
    )
    engine._validate_mission_scope(rule, {"summary": "fix"}, empty_ctx, empty_findings)
    assert len(empty_findings.violations) == 1
    assert empty_findings.violations[0].rule_id == "report.mission_scope"
    assert empty_findings.violations[0].severity == report_contract.FATAL
    assert "scripts/run_campaign.py" in empty_findings.violations[0].reason

    # Non-structural test-only change with explicit allowed_edit_paths=[] does not trip structural scope.
    test_only_findings = report_contract.ViolationCollector()
    test_only_ctx = report_contract.ReportValidationContext(
        changed_files=["tests/test_live_run_bugfixes_core.py"],
        mission_debug=explicit_empty_mission,
    )
    engine._validate_mission_scope(rule, {"summary": "test"}, test_only_ctx, test_only_findings)
    assert test_only_findings.violations == []

    # Absent or None allowed_edit_paths remains unrestricted/unspecified for backward compatibility.
    for unrestricted_candidate in (
        {"id": "mission-attributed-verifier-mismatch", "failure_category": "verifier_mismatch"},
        {
            "id": "mission-attributed-verifier-mismatch",
            "failure_category": "verifier_mismatch",
            "allowed_edit_paths": None,
        },
    ):
        unrestricted_findings = report_contract.ViolationCollector()
        unrestricted_ctx = report_contract.ReportValidationContext(
            changed_files=["scripts/run_campaign.py"],
            mission_debug={
                "evidence_summary": {"selected_candidate_id": "mission-attributed-verifier-mismatch"},
                "feature_candidates": [unrestricted_candidate],
            },
        )
        engine._validate_mission_scope(
            rule, {"summary": "fix"}, unrestricted_ctx, unrestricted_findings
        )
        assert unrestricted_findings.violations == []


def test_prepare_mission_debug_prefers_non_empty_scope_candidate_over_empty_scope(tmp_path):
    """When candidates intersect to mixed [] and non-empty scopes, select non-empty without skipping."""
    builder = WorkPacketBuilder(repo_root=tmp_path, memory_path=tmp_path / "trials")
    mission = {
        "evidence_summary": {},
        "feature_candidates": [
            {
                "id": "mission-attributed-disjoint-higher-rank",
                "title": "Disjoint higher-ranked candidate",
                "rationale": "disjoint from packet scope",
                "target_tasks": ["task-infra"],
                "affected_components": ["bench/harbor"],
                "allowed_edit_paths": [],
                "validation_contracts": ["contract-unit-suite"],
                "success_signal": "none",
                "priority": "P0",
            },
            {
                "id": "mission-attributed-overlapping-lower-rank",
                "title": "Overlapping candidate",
                "rationale": "overlaps crates/hl-worker-core",
                "target_tasks": ["task-worker"],
                "affected_components": ["crates/hl-worker-core/src/main.rs"],
                "allowed_edit_paths": ["crates/hl-worker-core"],
                "validation_contracts": ["contract-unit-suite"],
                "success_signal": "worker fix validated",
                "priority": "P1",
            },
        ],
    }

    prepared = builder.prepare_mission_debug(mission)
    evidence = prepared["evidence_summary"]
    assert "skip_codex_update" not in evidence
    assert evidence["selected_candidate_id"] == "mission-attributed-overlapping-lower-rank"
    assert evidence["filtered_empty_scope_candidate_ids"] == [
        "mission-attributed-disjoint-higher-rank"
    ]
    assert len(prepared["feature_candidates"]) == 1
    assert prepared["feature_candidates"][0]["id"] == "mission-attributed-overlapping-lower-rank"
    assert prepared["feature_candidates"][0]["allowed_edit_paths"] == ["crates/hl-worker-core"]
    assert len(prepared["candidate_audit"]) == 2

    # End-to-end WorkPacketBuilder.build with mixed infra (bench+tests) + worker-core failures
    # constrained to allowed_edit_paths=["crates/hl-worker-core/"]: skips disjoint infra candidate
    # and selects the overlapping worker-core candidate.
    infra_trial = TrialResult(
        trial_id="mixed-infra__1",
        task_id="infra-task",
        task_domain=TaskDomain.SOFTWARE_ENGINEERING,
        task_difficulty=TaskDifficulty.MEDIUM,
        status=TrialStatus.TIMEOUT,
        score=0.0,
        verified=False,
        metadata={
            "timeout_phase": "environment_start",
            "infra_error_detected": True,
            "score_exclusion_reason": "infrastructure_error",
        },
    )
    worker_trial = TrialResult(
        trial_id="mixed-worker__1",
        task_id="worker-task",
        task_domain=TaskDomain.SOFTWARE_ENGINEERING,
        task_difficulty=TaskDifficulty.MEDIUM,
        status=TrialStatus.FAILED,
        score=0.0,
        verified=True,
        verifier_output="AssertionError: mismatch",
    )
    mixed_packet = builder.build(
        failures=[infra_trial, worker_trial],
        current_harness={"version": "x"},
        allowed_edit_paths=["crates/hl-worker-core/"],
    )
    mixed_ev = mixed_packet.mission_debug["evidence_summary"]
    assert "skip_codex_update" not in mixed_ev
    assert len(mixed_packet.mission_debug["feature_candidates"]) == 1
    selected = mixed_packet.mission_debug["feature_candidates"][0]
    assert selected["allowed_edit_paths"] == ["crates/hl-worker-core"]
    assert mixed_ev["selected_candidate_id"] == selected["id"]
    assert mixed_ev.get("filtered_empty_scope_candidate_ids")


# ---------------------------------------------------------------------------
# Review Round 3 Finding #81-2 — prepare_mission_debug with allowed_edit_paths=None
# ---------------------------------------------------------------------------


def test_prepare_mission_debug_accepts_explicit_none_allowed_edit_paths(tmp_path):
    """Exact #81-2 repro: allowed_edit_paths=None must not raise ValidationError and matches omission."""
    builder = WorkPacketBuilder(repo_root=tmp_path, memory_path=tmp_path / "trials")
    mission_with_none = {
        "mission_id": "m1",
        "objective": "obj",
        "evidence_summary": {},
        "feature_candidates": [
            {
                "id": "mission-attributed-test-none",
                "title": "t",
                "rationale": "r",
                "success_signal": "s",
                "allowed_edit_paths": None,
            }
        ],
    }
    mission_omitted = {
        "mission_id": "m1",
        "objective": "obj",
        "evidence_summary": {},
        "feature_candidates": [
            {
                "id": "mission-attributed-test-none",
                "title": "t",
                "rationale": "r",
                "success_signal": "s",
            }
        ],
    }

    prepared_none = builder.prepare_mission_debug(mission_with_none)
    prepared_omitted = builder.prepare_mission_debug(mission_omitted)

    assert prepared_none["feature_candidates"] == prepared_omitted["feature_candidates"]
    assert len(prepared_none["feature_candidates"]) == 1
    assert "allowed_edit_paths" not in prepared_none["feature_candidates"][0]
    assert prepared_none["evidence_summary"]["selected_candidate_id"] == (
        "mission-attributed-test-none"
    )
    assert "skip_codex_update" not in prepared_none["evidence_summary"]
    assert "filtered_empty_scope_candidate_ids" not in prepared_none["evidence_summary"]

    # Confirm downstream _validate_mission_scope treats the prepared candidate as unrestricted.
    engine = CodexUpdateEngine(repo_root=tmp_path)
    rule = report_contract.rule_for_id("report.mission_scope")
    assert rule is not None
    findings = report_contract.ViolationCollector()
    ctx = report_contract.ReportValidationContext(
        changed_files=["scripts/run_campaign.py"],
        mission_debug=prepared_none,
    )
    engine._validate_mission_scope(rule, {"summary": "fix"}, ctx, findings)
    assert findings.violations == []

    # Mixed explicit [] and explicit None: empty-scope candidate is filtered out, None candidate is kept.
    mixed_empty_and_none = {
        "mission_id": "m2",
        "objective": "obj",
        "evidence_summary": {},
        "feature_candidates": [
            {
                "id": "mission-attributed-empty",
                "title": "empty",
                "rationale": "r",
                "success_signal": "s",
                "allowed_edit_paths": [],
            },
            {
                "id": "mission-attributed-none-fallback",
                "title": "none",
                "rationale": "r",
                "success_signal": "s",
                "allowed_edit_paths": None,
            },
        ],
    }
    prepared_mixed = builder.prepare_mission_debug(mixed_empty_and_none)
    assert "skip_codex_update" not in prepared_mixed["evidence_summary"]
    assert prepared_mixed["evidence_summary"]["filtered_empty_scope_candidate_ids"] == [
        "mission-attributed-empty"
    ]
    assert prepared_mixed["evidence_summary"]["selected_candidate_id"] == (
        "mission-attributed-none-fallback"
    )
    assert "allowed_edit_paths" not in prepared_mixed["feature_candidates"][0]

    # Mixed explicit None and non-empty scope: prefers non-empty scoped candidate.
    mixed_none_and_scoped = {
        "mission_id": "m3",
        "objective": "obj",
        "evidence_summary": {},
        "feature_candidates": [
            {
                "id": "mission-attributed-none-first",
                "title": "none",
                "rationale": "r",
                "success_signal": "s",
                "allowed_edit_paths": None,
            },
            {
                "id": "mission-attributed-scoped-second",
                "title": "scoped",
                "rationale": "r",
                "success_signal": "s",
                "allowed_edit_paths": ["bench"],
            },
        ],
    }
    prepared_prefer_scoped = builder.prepare_mission_debug(mixed_none_and_scoped)
    assert prepared_prefer_scoped["evidence_summary"]["selected_candidate_id"] == (
        "mission-attributed-scoped-second"
    )
    assert prepared_prefer_scoped["feature_candidates"][0]["allowed_edit_paths"] == ["bench"]
