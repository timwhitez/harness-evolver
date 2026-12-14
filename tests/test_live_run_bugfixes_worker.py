"""Regression tests for Live-Run Bugs #2 and #5 (ATIF metrics, timeout usage recovery, verification_checkpoint throttling)."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import subprocess
from threading import Event
from types import SimpleNamespace

from harbor.models.trajectories import Trajectory
import pytest

from bench.agent import HLAgent
from bench.harbor import HarborRunner
from bench.harbor_adapter import HLWorkerHarborAgent
from bench.usage import USAGE_SCHEMA, recover_usage_from_trajectory
from bench.worker_metrics import extract_trial_exclusive_usage
from harness.tools.base import ToolDef, ToolResult, ToolSchema
from harness.tools.done import DoneTool
from harness.tools.registry import ToolRegistry
from harness.tools.todo import TodoReadTool, TodoStore
from hl import submission_evidence as evidence
from hl.types import TaskDifficulty, TaskDomain, TrialResult, TrialStatus


@pytest.fixture(scope="module")
def worker_binary(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = Path(__file__).resolve().parents[1]
    source_crate = root / "crates" / "hl-worker-core"
    mirror_main = root / "bench" / "resources" / "hl-worker-core" / "src" / "main.rs"
    assert (source_crate / "src" / "main.rs").read_bytes() == mirror_main.read_bytes()
    target = tmp_path_factory.mktemp("live-bugfixes-worker-target")
    env = {**os.environ, "CARGO_BUILD_JOBS": "4"}
    subprocess.run(
        [
            "cargo",
            "build",
            "--offline",
            "--locked",
            "--quiet",
            "-j",
            "4",
            "--manifest-path",
            str(source_crate / "Cargo.toml"),
            "--target-dir",
            str(target),
        ],
        check=True,
        env=env,
    )
    return target / "debug" / "hl-worker-core"


class _StubTool(ToolDef):
    def __init__(self, name: str, output: str = "ok") -> None:
        self.name = name
        self.description = f"Stub {name} tool"
        self.output = output
        self.calls: list[dict] = []

    def get_schema(self) -> ToolSchema:
        return ToolSchema(parameters={"type": "object"}, description=self.description)

    def execute(self, **args) -> ToolResult:
        self.calls.append(dict(args))
        return ToolResult(success=True, output=self.output, error="", metadata={"stub": True})


def _llm_response(calls: list[tuple[str, dict]], usage: dict | None) -> SimpleNamespace:
    tool_calls = [
        SimpleNamespace(
            id=f"tc_{idx}_{name}",
            function=SimpleNamespace(name=name, arguments=json.dumps(args)),
        )
        for idx, (name, args) in enumerate(calls, start=1)
    ]
    return SimpleNamespace(
        usage=usage,
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="",
                    reasoning_content=None,
                    tool_calls=tool_calls,
                )
            )
        ],
    )


def _usage_payload(
    *,
    prompt_tokens: int,
    cached_tokens: int | None,
    completion_tokens: int,
    reasoning_tokens: int | None = None,
    total_tokens: int | None = None,
) -> dict:
    payload: dict = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }
    if cached_tokens is not None:
        payload["prompt_tokens_details"] = {"cached_tokens": cached_tokens}
    if reasoning_tokens is not None:
        payload["completion_tokens_details"] = {"reasoning_tokens": reasoning_tokens}
    if total_tokens is not None:
        payload["total_tokens"] = total_tokens
    return payload


def _build_registry() -> tuple[ToolRegistry, _StubTool, _StubTool]:
    registry = ToolRegistry()
    bash = _StubTool("bash", output="ok")
    write = _StubTool("write", output="written")
    store = TodoStore()
    registry.register(bash)
    registry.register(write)
    registry.register(TodoReadTool(store=store))
    registry.register(DoneTool())
    return registry, bash, write


def _write_minimal_harbor_job(
    job_dir: Path,
    *,
    trial_name: str,
    task_name: str,
    agent_result: dict,
    reward: float = 1.0,
    exception_info: dict | None = None,
    write_top_level: bool = True,
) -> Path:
    trial_dir = job_dir / trial_name
    (trial_dir / "agent").mkdir(parents=True, exist_ok=True)
    (trial_dir / "verifier").mkdir(parents=True, exist_ok=True)
    (trial_dir / "verifier" / "reward.txt").write_text(f"{reward}\n", encoding="utf-8")
    trial_payload = {
        "task_name": task_name,
        "trial_name": trial_name,
        "agent_info": {
            "name": "hl-worker",
            "version": "0.1.0",
            "model_info": {"name": "MiniMax-M4", "provider": "openai_compatible"},
        },
        "agent_result": agent_result,
        "verifier_result": {"rewards": {"reward": reward}},
        "exception_info": exception_info,
        "started_at": "2026-12-14T08:00:00Z",
        "finished_at": "2026-12-14T08:10:00Z",
    }
    (trial_dir / "result.json").write_text(json.dumps(trial_payload), encoding="utf-8")
    if write_top_level:
        top_level = {
            "n_total_trials": 1,
            "started_at": "2026-12-14T08:00:00Z",
            "finished_at": "2026-12-14T08:10:00Z",
            "stats": {
                "n_trials": 1,
                "n_completed_trials": 1,
                "n_errored_trials": 1 if exception_info else 0,
                "n_errors": 1 if exception_info else 0,
                "n_cancelled_trials": 0,
                "n_running_trials": 0,
                "n_pending_trials": 0,
            },
            "trial_results": [trial_payload],
        }
        (job_dir / "result.json").write_text(json.dumps(top_level), encoding="utf-8")
    return trial_dir


# ─────────────────────────────────────────────────────────────────────────────
# Bug #2a: Normal completion ATIF step metrics & final_metrics (strict ATIF-v1.4)
# ─────────────────────────────────────────────────────────────────────────────


def test_normal_completion_populates_atif_step_metrics_and_final_metrics(
    worker_binary: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("HL_WORKER_RUST_BIN", str(worker_binary))
    registry, _, _ = _build_registry()
    script = [
        # Turn 1 makes 2 parallel tool calls; step.metrics must attach once (no double count).
        _llm_response(
            [("bash", {"command": "ls -la"}), ("todo_read", {})],
            _usage_payload(
                prompt_tokens=2006,
                cached_tokens=1920,
                completion_tokens=300,
                reasoning_tokens=110,
                total_tokens=2306,
            ),
        ),
        # Turn 2 finishes with done.
        _llm_response(
            [("done", {"summary": "all done"})],
            _usage_payload(
                prompt_tokens=3050,
                cached_tokens=2900,
                completion_tokens=150,
                reasoning_tokens=40,
                total_tokens=3200,
            ),
        ),
    ]

    def fake_completion(**_kwargs):
        assert script, "unexpected extra LLM call"
        return script.pop(0)

    monkeypatch.setattr("bench.agent.litellm.completion", fake_completion)

    job_dir = tmp_path / "job_normal"
    trial_dir = job_dir / "fix-ocaml-gc__1"
    agent_dir = trial_dir / "agent"
    adapter = HLWorkerHarborAgent(logs_dir=agent_dir, model_name="MiniMax-M4")
    worker = HLAgent(tool_registry=registry)
    monkeypatch.setattr(adapter, "_build_agent", lambda *_args: worker)
    monkeypatch.setattr(adapter, "_build_environment_registry", lambda *_args: registry)

    context = SimpleNamespace()
    asyncio.run(
        adapter.run(
            "Fix GC bug",
            SimpleNamespace(environment_name="fix-ocaml-gc"),
            context,
        )
    )

    # 1. trajectory.jsonl token_usage_observation events carry per-turn & cumulative raw counts.
    jsonl_events = [
        json.loads(line)
        for line in (agent_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    obs_events = [e for e in jsonl_events if e.get("type") == "token_usage_observation"]
    assert len(obs_events) == 2
    assert obs_events[0]["prompt_tokens"] == 2006
    assert obs_events[0]["cached_tokens"] == 1920
    assert obs_events[0]["completion_tokens"] == 300
    assert obs_events[0]["reasoning_tokens"] == 110
    assert obs_events[0]["total_tokens"] == 2306
    assert obs_events[0]["usage"] == {"input": 86, "cache": 1920, "output": 300}
    assert obs_events[1]["cumulative_prompt_tokens"] == 5056
    assert obs_events[1]["cumulative_cached_tokens"] == 4820
    assert obs_events[1]["cumulative_completion_tokens"] == 450
    assert obs_events[1]["cumulative_reasoning_tokens"] == 150
    assert obs_events[1]["cumulative_total_tokens"] == 5506
    assert obs_events[1]["cumulative_usage"] == {"input": 236, "cache": 4820, "output": 450}

    # 2. trajectory.json passes strict Harbor ATIF validation with step metrics & final_metrics.
    atif_path = agent_dir / "trajectory.json"
    assert atif_path.is_file()
    raw_atif = json.loads(atif_path.read_text(encoding="utf-8"))
    validated = Trajectory.model_validate(raw_atif, strict=True)
    assert validated.schema_version == "ATIF-v1.4"

    # Metrics appear only on agent steps and exactly once per LLM turn (2 turns, not 3 tool calls).
    metered_steps = [step for step in validated.steps if step.metrics is not None]
    assert len(metered_steps) == 2
    assert all(step.source == "agent" for step in metered_steps)
    assert sum(step.metrics.prompt_tokens for step in metered_steps) == 5056
    assert sum(step.metrics.cached_tokens for step in metered_steps) == 4820
    assert sum(step.metrics.completion_tokens for step in metered_steps) == 450
    assert metered_steps[0].metrics.extra["reasoning_tokens"] == 110
    assert metered_steps[1].metrics.extra["reasoning_tokens"] == 40

    assert validated.final_metrics is not None
    assert validated.final_metrics.total_steps == len(validated.steps)
    assert validated.final_metrics.total_prompt_tokens == 5056
    assert validated.final_metrics.total_cached_tokens == 4820
    assert validated.final_metrics.total_completion_tokens == 450
    assert validated.final_metrics.extra is not None
    assert validated.final_metrics.extra["token_usage_schema"] == USAGE_SCHEMA
    assert validated.final_metrics.extra["token_usage_status"] == "complete"
    assert validated.final_metrics.extra["uncached_input_tokens"] == 236
    assert validated.final_metrics.extra["reasoning_tokens"] == 150
    assert validated.final_metrics.extra["total_tokens"] == 5506
    assert validated.final_metrics.extra["calls"] == 2

    # 3. Passes Harbor submission evidence ATIF gate end-to-end.
    _write_minimal_harbor_job(
        job_dir,
        trial_name="fix-ocaml-gc__1",
        task_name="fix-ocaml-gc",
        agent_result=vars(context),
        reward=1.0,
    )
    job_ev = evidence.inspect_job(job_dir, require_atif=True)
    assert job_ev.score == 1.0


def test_atif_incomplete_and_zero_cache_usage_preserve_exact_semantics(
    worker_binary: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("HL_WORKER_RUST_BIN", str(worker_binary))
    registry, _, _ = _build_registry()
    script = [
        _llm_response(
            [("todo_read", {})],
            _usage_payload(prompt_tokens=100, cached_tokens=0, completion_tokens=20),
        ),
        # Turn 2 omits cache breakdown -> total_cached_tokens and uncached_input_tokens must stay None.
        _llm_response(
            [("done", {"summary": "ok"})],
            _usage_payload(prompt_tokens=200, cached_tokens=None, completion_tokens=30),
        ),
    ]
    monkeypatch.setattr("bench.agent.litellm.completion", lambda **_kw: script.pop(0))

    agent_dir = tmp_path / "incomplete_agent"
    adapter = HLWorkerHarborAgent(logs_dir=agent_dir, model_name="MiniMax-M4")
    worker = HLAgent(tool_registry=registry)
    monkeypatch.setattr(adapter, "_build_agent", lambda *_args: worker)
    monkeypatch.setattr(adapter, "_build_environment_registry", lambda *_args: registry)
    context = SimpleNamespace()
    asyncio.run(adapter.run("Do task", SimpleNamespace(environment_name="t-inc"), context))

    raw_atif = json.loads((agent_dir / "trajectory.json").read_text(encoding="utf-8"))
    validated = Trajectory.model_validate(raw_atif, strict=True)
    assert validated.final_metrics is not None
    assert validated.final_metrics.total_prompt_tokens == 300
    assert validated.final_metrics.total_completion_tokens == 50
    assert validated.final_metrics.total_cached_tokens is None
    assert validated.final_metrics.extra is not None
    assert validated.final_metrics.extra["token_usage_schema"] == USAGE_SCHEMA
    assert validated.final_metrics.extra["token_usage_status"] == "incomplete"
    assert validated.final_metrics.extra["unknown_fields"] == ["cache", "input"]
    assert "uncached_input_tokens" not in validated.final_metrics.extra


# ─────────────────────────────────────────────────────────────────────────────
# Bug #2b: AgentTimeoutError / CancelledError ATIF write & token_usage recovery
# ─────────────────────────────────────────────────────────────────────────────


def test_cancelled_timeout_writes_valid_atif_and_preserves_live_token_usage(
    worker_binary: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("HL_WORKER_RUST_BIN", str(worker_binary))
    registry, _, _ = _build_registry()
    blocked, release, finished = Event(), Event(), Event()
    call_index = 0

    def completion(**_kwargs):
        nonlocal call_index
        call_index += 1
        if call_index == 1:
            return _llm_response(
                [("bash", {"command": "echo step1"})],
                _usage_payload(
                    prompt_tokens=2006,
                    cached_tokens=1920,
                    completion_tokens=300,
                    reasoning_tokens=75,
                    total_tokens=2306,
                ),
            )
        blocked.set()
        assert release.wait(10), "timeout fixture must unblock"
        return _llm_response([("done", {"summary": "late"})], None)

    monkeypatch.setattr("bench.agent.litellm.completion", completion)

    job_dir = tmp_path / "job_timeout_pass"
    trial_dir = job_dir / "circuit-fibsqrt__1"
    agent_dir = trial_dir / "agent"
    worker = HLAgent(tool_registry=registry)
    orig_run = worker.run

    def tracked_run(*args, **kwargs):
        try:
            return orig_run(*args, **kwargs)
        finally:
            finished.set()

    monkeypatch.setattr(worker, "run", tracked_run)
    adapter = HLWorkerHarborAgent(logs_dir=agent_dir, model_name="MiniMax-M4")
    monkeypatch.setattr(adapter, "_build_agent", lambda *_args: worker)
    monkeypatch.setattr(adapter, "_build_environment_registry", lambda *_args: registry)
    context = SimpleNamespace()

    async def scenario() -> None:
        task = asyncio.create_task(
            adapter.run(
                "Build fibsqrt circuit",
                SimpleNamespace(environment_name="circuit-fibsqrt"),
                context,
            )
        )
        try:
            async with asyncio.timeout(5):
                while not blocked.is_set():
                    await asyncio.sleep(0.01)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 2)

            # Immediately upon cancellation (before the in-flight model thread returns):
            # 1) AgentContext has live cumulative tokens and v1 observation.
            assert context.n_input_tokens == 86
            assert context.n_cache_tokens == 1920
            assert context.n_output_tokens == 300
            assert context.metadata["token_usage_observation"]["schema"] == USAGE_SCHEMA
            assert context.metadata["token_usage_observation"]["status"] == "complete"
            assert context.metadata["token_usage_observation"]["calls"] == 1

            # 2) Valid ATIF trajectory.json is already written to disk with metrics!
            atif_path = agent_dir / "trajectory.json"
            assert atif_path.is_file()
            validated = Trajectory.model_validate(
                json.loads(atif_path.read_text(encoding="utf-8")),
                strict=True,
            )
            assert validated.final_metrics is not None
            assert validated.final_metrics.total_prompt_tokens == 2006
            assert validated.final_metrics.total_cached_tokens == 1920
            assert validated.final_metrics.total_completion_tokens == 300
            assert validated.final_metrics.extra is not None
            assert validated.final_metrics.extra["uncached_input_tokens"] == 86
            assert validated.final_metrics.extra["reasoning_tokens"] == 75
            assert any(
                step.source == "agent" and step.metrics is not None
                for step in validated.steps
            )
        finally:
            release.set()
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        async with asyncio.timeout(5):
            while not finished.is_set():
                await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)

    asyncio.run(scenario())

    # Even when Harbor records AgentTimeoutError alongside verifier reward 1.0
    # (like circuit-fibsqrt__JBESo8n), the final trajectory.json on disk stays
    # valid strict ATIF-v1.4 and HarborRunner parses full pass + token usage!
    post_late_atif = Trajectory.model_validate(
        json.loads((agent_dir / "trajectory.json").read_text(encoding="utf-8")),
        strict=True,
    )
    assert post_late_atif.final_metrics is not None
    assert post_late_atif.final_metrics.total_prompt_tokens == 2006
    assert post_late_atif.final_metrics.total_cached_tokens == 1920
    assert post_late_atif.final_metrics.total_completion_tokens == 300

    _write_minimal_harbor_job(
        job_dir,
        trial_name="circuit-fibsqrt__1",
        task_name="circuit-fibsqrt",
        agent_result=vars(context),
        reward=1.0,
        exception_info={
            "exception_type": "AgentTimeoutError",
            "exception_message": "Agent execution timed out after 3600.0 seconds",
        },
    )
    parsed = HarborRunner().parse_job_dir(job_dir, task_id="circuit-fibsqrt")
    assert parsed.status == TrialStatus.PASSED
    assert parsed.verified is True
    assert parsed.score == 1.0
    assert parsed.metadata["verified_pass_with_agent_exception"] is True
    assert parsed.token_usage == {"input": 86, "cache": 1920, "output": 300}
    assert parsed.metadata["token_usage_observation"]["schema"] == USAGE_SCHEMA
    assert parsed.metadata["token_usage_observation"]["status"] == "complete"
    assert parsed.metadata["trial_metrics"]["cache_hit_ratio"] == round(1920 / 2006, 4)


def test_adapter_finally_writes_valid_atif_on_unexpected_exception(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    registry, _, _ = _build_registry()
    agent_dir = tmp_path / "crash_agent"
    adapter = HLWorkerHarborAgent(logs_dir=agent_dir, model_name="MiniMax-M4")
    worker = HLAgent(tool_registry=registry)

    def crashing_run(_instruction, _ctx):
        worker._append_trajectory(
            {
                "type": "token_usage_observation",
                "turn": 1,
                "schema": USAGE_SCHEMA,
                "status": "complete",
                "unknown_fields": [],
                "diagnostics": [],
                "usage": {"input": 40, "cache": 160, "output": 25},
                "cumulative_usage": {"input": 40, "cache": 160, "output": 25},
                "prompt_tokens": 200,
                "cached_tokens": 160,
                "completion_tokens": 25,
                "total_tokens": 225,
                "cumulative_prompt_tokens": 200,
                "cumulative_cached_tokens": 160,
                "cumulative_completion_tokens": 25,
                "cumulative_total_tokens": 225,
            }
        )
        worker._append_trajectory(
            {
                "type": "tool_call",
                "turn": 1,
                "tool": "bash",
                "args": {"command": "echo hi"},
                "output": "hi",
                "success": True,
            }
        )
        raise RuntimeError("unexpected host failure")

    monkeypatch.setattr(worker, "run", crashing_run)
    monkeypatch.setattr(adapter, "_build_agent", lambda *_args: worker)
    monkeypatch.setattr(adapter, "_build_environment_registry", lambda *_args: registry)

    with pytest.raises(RuntimeError, match="unexpected host failure"):
        asyncio.run(
            adapter.run(
                "Run task",
                SimpleNamespace(environment_name="crash-task"),
                SimpleNamespace(),
            )
        )

    atif_path = agent_dir / "trajectory.json"
    assert atif_path.is_file()
    validated = Trajectory.model_validate(
        json.loads(atif_path.read_text(encoding="utf-8")),
        strict=True,
    )
    assert validated.final_metrics is not None
    assert validated.final_metrics.total_prompt_tokens == 200
    assert validated.final_metrics.total_cached_tokens == 160
    assert validated.final_metrics.total_completion_tokens == 25
    assert validated.final_metrics.total_steps == len(validated.steps)


def test_harbor_runner_multi_attempt_subdir_recovery_aggregates_recovered_usage(
    tmp_path: Path,
) -> None:
    job_dir = tmp_path / "job_multi_timeout"
    att1_dir = _write_minimal_harbor_job(
        job_dir,
        trial_name="video-processing__1",
        task_name="video-processing",
        agent_result={"n_input_tokens": None, "n_cache_tokens": None, "n_output_tokens": None},
        reward=0.0,
        exception_info={
            "exception_type": "AgentTimeoutError",
            "exception_message": "Agent execution timed out after 3600.0 seconds",
        },
        write_top_level=False,
    )
    att2_dir = _write_minimal_harbor_job(
        job_dir,
        trial_name="video-processing__2",
        task_name="video-processing",
        agent_result={"n_input_tokens": None, "n_cache_tokens": None, "n_output_tokens": None},
        reward=0.0,
        exception_info={
            "exception_type": "AgentTimeoutError",
            "exception_message": "Agent execution timed out after 3600.0 seconds",
        },
        write_top_level=False,
    )
    (att1_dir / "agent" / "trajectory.jsonl").write_text(
        json.dumps(
            {
                "type": "token_usage_observation",
                "turn": 1,
                "schema": USAGE_SCHEMA,
                "status": "complete",
                "unknown_fields": [],
                "diagnostics": [],
                "usage": {"input": 100, "cache": 900, "output": 50},
                "prompt_tokens": 1000,
                "cached_tokens": 900,
                "completion_tokens": 50,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    att2_atif = {
        "schema_version": "ATIF-v1.4",
        "session_id": "s-vp-2",
        "agent": {"name": "hl-worker", "version": "0.1.0"},
        "steps": [{"step_id": 1, "source": "system", "message": "worker_run_recorded"}],
        "final_metrics": {
            "total_steps": 1,
            "total_prompt_tokens": 2000,
            "total_cached_tokens": 1800,
            "total_completion_tokens": 100,
            "extra": {
                "token_usage_schema": USAGE_SCHEMA,
                "token_usage_status": "complete",
                "uncached_input_tokens": 200,
                "unknown_fields": [],
                "diagnostics": [],
                "calls": 1,
            },
        },
    }
    Trajectory.model_validate(att2_atif, strict=True)
    (att2_dir / "agent" / "trajectory.json").write_text(
        json.dumps(att2_atif),
        encoding="utf-8",
    )

    agg = HarborRunner().parse_job_dir(job_dir, task_id="video-processing")
    assert agg.metadata["subdirectory_attempt_recovery"] is True
    assert agg.token_usage == {"input": 300, "cache": 2700, "output": 150}
    assert agg.metadata["token_usage_observation"]["schema"] == USAGE_SCHEMA
    assert agg.metadata["token_usage_observation"]["status"] == "complete"
    assert agg.metadata["trial_metrics"]["cache_hit_ratio"] == 0.9


def test_harbor_runner_recovers_token_usage_from_trajectory_jsonl_on_timeout(
    tmp_path: Path,
) -> None:
    job_dir = tmp_path / "job_recover_jsonl"
    trial_dir = _write_minimal_harbor_job(
        job_dir,
        trial_name="video-processing__1",
        task_name="video-processing",
        agent_result={
            "n_input_tokens": None,
            "n_cache_tokens": None,
            "n_output_tokens": None,
            "metadata": {
                "worker_status": "cancelled",
                "worker_verified": False,
                "turn_count": 2,
                "tool_calls": 3,
                "worker_metrics_observation": {
                    "schema": "worker_metrics_v1",
                    "status": "partial",
                },
            },
        },
        reward=0.0,
        exception_info={
            "exception_type": "AgentTimeoutError",
            "exception_message": "Agent execution timed out after 3600.0 seconds",
        },
    )
    (trial_dir / "agent" / "trajectory.jsonl").write_text(
        "\n".join(
            json.dumps(event)
            for event in [
                {
                    "type": "token_usage_observation",
                    "turn": 1,
                    "schema": USAGE_SCHEMA,
                    "status": "complete",
                    "unknown_fields": [],
                    "diagnostics": [],
                    "usage": {"input": 100, "cache": 900, "output": 50},
                    "cumulative_usage": {"input": 100, "cache": 900, "output": 50},
                    "prompt_tokens": 1000,
                    "cached_tokens": 900,
                    "completion_tokens": 50,
                    "reasoning_tokens": 20,
                    "total_tokens": 1050,
                },
                {
                    "type": "token_usage_observation",
                    "turn": 2,
                    "schema": USAGE_SCHEMA,
                    "status": "complete",
                    "unknown_fields": [],
                    "diagnostics": [],
                    "usage": {"input": 50, "cache": 1950, "output": 70},
                    "cumulative_usage": {"input": 150, "cache": 2850, "output": 120},
                    "prompt_tokens": 2000,
                    "cached_tokens": 1950,
                    "completion_tokens": 70,
                    "reasoning_tokens": 30,
                    "total_tokens": 2070,
                },
                {"type": "rust_worker_core_cancelled", "reason": "harbor_agent_cancelled"},
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    parsed = HarborRunner().parse_job_dir(job_dir, task_id="video-processing")
    assert parsed.status == TrialStatus.TIMEOUT
    assert parsed.token_usage == {"input": 150, "cache": 2850, "output": 120}
    obs = parsed.metadata["token_usage_observation"]
    assert obs["schema"] == USAGE_SCHEMA
    assert obs["status"] == "complete"
    assert obs["calls"] == 2
    assert obs["recovered_from"] == "trajectory.jsonl"
    assert parsed.metadata["trial_metrics"]["cache_hit_ratio"] == 0.95
    excl, _, status = extract_trial_exclusive_usage(parsed)
    assert status == "complete"
    assert excl == {"uncached_input": 150, "cached_input": 2850, "output": 120}


def test_harbor_runner_recovers_token_usage_from_atif_json_and_preserves_incomplete_contract(
    tmp_path: Path,
) -> None:
    # Case 1: Only trajectory.json (ATIF-v1.4) exists, top-level result.json absent (subdir recovery).
    job_atif = tmp_path / "job_recover_atif"
    trial_dir = _write_minimal_harbor_job(
        job_atif,
        trial_name="regex-log__1",
        task_name="regex-log",
        agent_result={
            "n_input_tokens": None,
            "n_cache_tokens": None,
            "n_output_tokens": None,
            "metadata": {"worker_status": "cancelled", "turn_count": 3},
        },
        reward=0.0,
        exception_info={
            "exception_type": "AgentTimeoutError",
            "exception_message": "Agent execution timed out after 900.0 seconds",
        },
        write_top_level=False,
    )
    atif_doc = {
        "schema_version": "ATIF-v1.4",
        "session_id": "s-regex",
        "agent": {"name": "hl-worker", "version": "0.1.0", "model_name": "MiniMax-M4"},
        "steps": [
            {
                "step_id": 1,
                "source": "agent",
                "message": "tool_call:bash",
                "metrics": {
                    "prompt_tokens": 1200,
                    "cached_tokens": 1000,
                    "completion_tokens": 80,
                },
            }
        ],
        "final_metrics": {
            "total_steps": 1,
            "total_prompt_tokens": 1200,
            "total_cached_tokens": 1000,
            "total_completion_tokens": 80,
            "extra": {
                "token_usage_schema": USAGE_SCHEMA,
                "token_usage_status": "complete",
                "uncached_input_tokens": 200,
                "unknown_fields": [],
                "diagnostics": [],
                "calls": 1,
            },
        },
    }
    Trajectory.model_validate(atif_doc, strict=True)
    (trial_dir / "agent" / "trajectory.json").write_text(
        json.dumps(atif_doc),
        encoding="utf-8",
    )

    recovered = HarborRunner().parse_job_dir(job_atif, task_id="regex-log")
    assert recovered.token_usage == {"input": 200, "cache": 1000, "output": 80}
    assert recovered.metadata["token_usage_observation"]["schema"] == USAGE_SCHEMA
    assert recovered.metadata["token_usage_observation"]["status"] == "complete"
    assert recovered.metadata["token_usage_observation"]["recovered_from"] == "trajectory.json"
    assert recovered.metadata["trial_metrics"]["cache_hit_ratio"] == round(1000 / 1200, 4)

    # Case 2: Incomplete trajectory.jsonl (missing cache on turn 2) must NOT fabricate input/cache.
    job_incomplete = tmp_path / "job_recover_incomplete"
    inc_dir = _write_minimal_harbor_job(
        job_incomplete,
        trial_name="regex-log__2",
        task_name="regex-log",
        agent_result={"n_input_tokens": None, "n_cache_tokens": None, "n_output_tokens": None},
        reward=0.0,
        exception_info={
            "exception_type": "AgentTimeoutError",
            "exception_message": "Agent execution timed out after 900.0 seconds",
        },
    )
    (inc_dir / "agent" / "trajectory.jsonl").write_text(
        "\n".join(
            json.dumps(e)
            for e in [
                {
                    "type": "token_usage_observation",
                    "turn": 1,
                    "schema": USAGE_SCHEMA,
                    "status": "complete",
                    "unknown_fields": [],
                    "diagnostics": [],
                    "usage": {"input": 50, "cache": 100, "output": 20},
                },
                {
                    "type": "token_usage_observation",
                    "turn": 2,
                    "schema": USAGE_SCHEMA,
                    "status": "incomplete",
                    "unknown_fields": ["input", "cache"],
                    "diagnostics": ["missing_cache"],
                    "usage": {"output": 35},
                },
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    parsed_inc = HarborRunner().parse_job_dir(job_incomplete, task_id="regex-log")
    assert parsed_inc.token_usage == {"output": 55}
    assert parsed_inc.metadata["token_usage_observation"]["status"] == "incomplete"
    assert parsed_inc.metadata["token_usage_observation"]["unknown_fields"] == ["cache", "input"]
    excl, _, reason = extract_trial_exclusive_usage(parsed_inc)
    assert excl is None
    assert reason == "missing_cache_breakdown"

    # Case 3: Legacy count-less trajectory.jsonl must stay empty (never fabricate zeros).
    job_legacy = tmp_path / "job_legacy_countless"
    leg_dir = _write_minimal_harbor_job(
        job_legacy,
        trial_name="regex-log__3",
        task_name="regex-log",
        agent_result={"n_input_tokens": None, "n_cache_tokens": None, "n_output_tokens": None},
        reward=0.0,
        exception_info={
            "exception_type": "AgentTimeoutError",
            "exception_message": "Agent execution timed out after 900.0 seconds",
        },
    )
    (leg_dir / "agent" / "trajectory.jsonl").write_text(
        json.dumps(
            {
                "type": "token_usage_observation",
                "turn": 1,
                "schema": USAGE_SCHEMA,
                "status": "complete",
                "unknown_fields": [],
                "diagnostics": [],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    parsed_leg = HarborRunner().parse_job_dir(job_legacy, task_id="regex-log")
    assert parsed_leg.token_usage == {}
    assert parsed_leg.metadata["token_usage_observation"]["status"] != "complete"


# ─────────────────────────────────────────────────────────────────────────────
# Bug #5: verification_checkpoint throttling via Rust Worker bridge
# ─────────────────────────────────────────────────────────────────────────────


def test_verification_checkpoint_throttled_by_cooldown_and_max_cap_via_rust_bridge(
    worker_binary: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("HL_WORKER_RUST_BIN", str(worker_binary))
    registry, _, _ = _build_registry()
    # 22 consecutive turns writing files with zero local verification, then done.
    script = [
        _llm_response(
            [("write", {"file_path": str(tmp_path / f"f{i}.py"), "content": f"x = {i}\n"})],
            _usage_payload(prompt_tokens=100, cached_tokens=80, completion_tokens=10),
        )
        for i in range(1, 23)
    ]
    script.append(
        _llm_response(
            [("done", {"summary": "done after edits"})],
            _usage_payload(prompt_tokens=100, cached_tokens=80, completion_tokens=10),
        )
    )
    monkeypatch.setattr("bench.agent.litellm.completion", lambda **_kw: script.pop(0))

    agent = HLAgent(tool_registry=registry)
    agent.verification_checkpoint_min_tool_calls = 4
    agent.verification_checkpoint_cooldown_turns = 4
    agent.verification_checkpoint_max = 4
    result = agent.run("Edit files iteratively", {"task_id": "throttle-test"})

    checkpoints = [e for e in result.trajectory if e.get("type") == "verification_checkpoint"]
    turns = [int(e["turn"]) for e in checkpoints]
    assert len(checkpoints) == 4
    assert turns == [4, 8, 12, 16]
    assert all(b - a >= 4 for a, b in zip(turns, turns[1:]))
    assert result.turn_count == 23


def test_readonly_redirections_and_quoted_gt_do_not_trigger_verification_checkpoint(
    worker_binary: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("HL_WORKER_RUST_BIN", str(worker_binary))
    registry, _, _ = _build_registry()
    commands = [
        "cd /app/ocaml && ls -la && git status 2>&1 | head -50",
        "cd /app/ocaml && awk 'NR>=600 && NR<=680' runtime/shared_heap.c | cat -n",
        "cd /app/ocaml && grep -n foo runtime/*.c 2>/dev/null | head -20",
        "cd /app && python3 -c \"if 5 > 3: print('ok')\"",
        "cd /app && python3 - <<'PY'\nif 5 > 3:\n    print('ok')\nPY",
        "cd /app/ocaml && awk 'NR>=10 && NR<=40' runtime/shared_heap.c | cat -n",
    ]
    script = [
        _llm_response(
            [("bash", {"command": cmd})],
            _usage_payload(prompt_tokens=100, cached_tokens=80, completion_tokens=10),
        )
        for cmd in commands
    ]
    script.append(
        _llm_response(
            [("done", {"summary": "inspection finished"})],
            _usage_payload(prompt_tokens=100, cached_tokens=80, completion_tokens=10),
        )
    )
    monkeypatch.setattr("bench.agent.litellm.completion", lambda **_kw: script.pop(0))

    agent = HLAgent(tool_registry=registry)
    agent.verification_checkpoint_min_tool_calls = 2
    result = agent.run("Inspect code", {"task_id": "readonly-check"})

    checkpoints = [e for e in result.trajectory if e.get("type") == "verification_checkpoint"]
    assert checkpoints == []


# ─────────────────────────────────────────────────────────────────────────────
# Live-Fix Review Round 1 regressions (#67-1, #67-2, #67-5, #67-6, #67-7)
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("obs_status", "diagnostics"),
    [
        ("invalid", ["invalid_input"]),
        ("incomplete", ["missing_input", "missing_cache", "missing_output"]),
        ("unknown", ["provider_unknown"]),
    ],
)
def test_recover_usage_from_trajectory_fails_closed_on_empty_noncomplete_events(
    obs_status: str,
    diagnostics: list[str],
) -> None:
    events = [
        {
            "type": "token_usage_observation",
            "turn": 1,
            "schema": USAGE_SCHEMA,
            "status": obs_status,
            "unknown_fields": ["input", "cache", "output"],
            "diagnostics": diagnostics,
            "usage": {},
            "cumulative_usage": {},
        }
    ]
    atif_doc = {
        "schema_version": "ATIF-v1.4",
        "final_metrics": {
            "total_steps": 1,
            "total_prompt_tokens": 999,
            "total_completion_tokens": 88,
        },
        "steps": [],
    }

    # Must NOT fall through to legacy ATIF final_metrics.
    usage_with_atif, obs_with_atif = recover_usage_from_trajectory(events, atif_doc=atif_doc)
    assert usage_with_atif == {}
    assert obs_with_atif is not None
    assert obs_with_atif["schema"] == USAGE_SCHEMA
    assert obs_with_atif["status"] == obs_status
    assert obs_with_atif["unknown_fields"] == ["cache", "input", "output"]
    assert obs_with_atif["diagnostics"] == sorted(diagnostics)
    assert obs_with_atif["recovered_from"] == "trajectory.jsonl"

    # Must NOT drop observation when atif_doc is None.
    usage_without_atif, obs_without_atif = recover_usage_from_trajectory(events, atif_doc=None)
    assert usage_without_atif == {}
    assert obs_without_atif == obs_with_atif


@pytest.mark.parametrize("atif_status", ["unknown", "invalid", "incomplete"])
def test_recover_usage_from_atif_v1_schema_never_falls_through_to_legacy(
    atif_status: str,
) -> None:
    atif_doc = {
        "schema_version": "ATIF-v1.4",
        "session_id": "s-v1-closed",
        "agent": {"name": "hl-worker", "version": "0.1.0"},
        "steps": [
            {
                "step_id": 1,
                "source": "agent",
                "message": "tool_call:bash",
                "metrics": {
                    "prompt_tokens": 500,
                    "completion_tokens": 100,
                },
            }
        ],
        "final_metrics": {
            "total_steps": 1,
            "total_prompt_tokens": 500,
            "total_completion_tokens": 100,
            "extra": {
                "token_usage_schema": USAGE_SCHEMA,
                "token_usage_status": atif_status,
                "unknown_fields": ["input", "cache", "output"],
                "diagnostics": ["upstream_tainted"],
                "calls": 2,
            },
        },
    }
    Trajectory.model_validate(atif_doc, strict=True)

    recovered, obs = recover_usage_from_trajectory([], atif_doc=atif_doc)
    assert recovered == {}
    assert obs == {
        "schema": USAGE_SCHEMA,
        "status": atif_status,
        "unknown_fields": ["cache", "input", "output"],
        "diagnostics": ["upstream_tainted"],
        "recovered_from": "trajectory.json",
        "calls": 2,
    }


def test_partial_publish_clears_stale_turn1_context_tokens_when_turn2_drops_fields(
    tmp_path: Path,
) -> None:
    agent_dir = tmp_path / "stale_ctx"
    adapter = HLWorkerHarborAgent(logs_dir=agent_dir, model_name="MiniMax-M4")
    run_id = "run-stale-clear"
    adapter._reset_live_trajectory(run_id)

    context = SimpleNamespace(
        n_input_tokens=100,
        n_cache_tokens=500,
        n_output_tokens=50,
        metadata={
            "worker_status": "cancelled",
            "worker_verified": False,
            "turn_count": 1,
            "tool_calls": 1,
            "worker_metrics_observation": {
                "schema": "worker_metrics_v1",
                "status": "partial",
            },
            "token_usage_observation": {
                "schema": USAGE_SCHEMA,
                "status": "complete",
                "calls": 1,
                "unknown_fields": [],
                "diagnostics": [],
            },
        },
    )

    late_incomplete = TrialResult(
        trial_id="t-stale",
        task_id="t-stale",
        task_domain=TaskDomain.SOFTWARE_ENGINEERING,
        task_difficulty=TaskDifficulty.MEDIUM,
        status=TrialStatus.ERROR,
        turn_count=2,
        token_usage={"output": 80},
        metadata={
            "worker_metrics_observation": {
                "schema": "worker_metrics_v1",
                "status": "partial",
            },
            "token_usage_observation": {
                "schema": USAGE_SCHEMA,
                "status": "incomplete",
                "calls": 2,
                "unknown_fields": ["cache", "input"],
                "diagnostics": ["missing_cache"],
            },
        },
    )
    adapter._publish_worker_result(late_incomplete, context, run_id, partial=True)
    assert context.n_input_tokens is None
    assert context.n_cache_tokens is None
    assert context.n_output_tokens == 80
    assert context.metadata["token_usage_observation"]["status"] == "incomplete"
    assert context.metadata["token_usage_observation"]["unknown_fields"] == ["cache", "input"]

    # When an invalid run drops all fields, all three context counters clear to None.
    late_invalid = TrialResult(
        trial_id="t-stale",
        task_id="t-stale",
        task_domain=TaskDomain.SOFTWARE_ENGINEERING,
        task_difficulty=TaskDifficulty.MEDIUM,
        status=TrialStatus.ERROR,
        turn_count=3,
        token_usage={},
        metadata={
            "worker_metrics_observation": {
                "schema": "worker_metrics_v1",
                "status": "partial",
            },
            "token_usage_observation": {
                "schema": USAGE_SCHEMA,
                "status": "invalid",
                "calls": 3,
                "unknown_fields": ["cache", "input", "output"],
                "diagnostics": ["invalid_input", "invalid_output"],
            },
        },
    )
    adapter._publish_worker_result(late_invalid, context, run_id, partial=True)
    assert context.n_input_tokens is None
    assert context.n_cache_tokens is None
    assert context.n_output_tokens is None
    atif = Trajectory.model_validate(
        json.loads((agent_dir / "trajectory.json").read_text(encoding="utf-8")),
        strict=True,
    )
    assert atif.final_metrics is not None
    assert atif.final_metrics.total_prompt_tokens is None
    assert atif.final_metrics.total_cached_tokens is None
    assert atif.final_metrics.total_completion_tokens is None
    assert atif.final_metrics.extra is not None
    assert atif.final_metrics.extra["token_usage_status"] == "invalid"
    assert "uncached_input_tokens" not in atif.final_metrics.extra


def test_build_atif_final_metrics_respects_explicit_empty_usage_and_legacy_bridge_prompt(
    tmp_path: Path,
) -> None:
    adapter = HLWorkerHarborAgent(logs_dir=tmp_path / "atif_metrics", model_name="MiniMax-M4")

    # 1. Explicit token_usage={} on an invalid run must NOT be overridden by recovered_usage.
    turn1_complete = {
        "type": "token_usage_observation",
        "turn": 1,
        "schema": USAGE_SCHEMA,
        "status": "complete",
        "unknown_fields": [],
        "diagnostics": [],
        "usage": {"input": 100, "cache": 900, "output": 40},
        "cumulative_usage": {"input": 100, "cache": 900, "output": 40},
        "prompt_tokens": 1000,
        "cached_tokens": 900,
        "completion_tokens": 40,
        "total_tokens": 1040,
        "cumulative_prompt_tokens": 1000,
        "cumulative_cached_tokens": 900,
        "cumulative_completion_tokens": 40,
        "cumulative_total_tokens": 1040,
    }
    invalid_atif = adapter._build_atif_trajectory(
        [],
        [turn1_complete],
        token_usage={},
        token_usage_observation={
            "schema": USAGE_SCHEMA,
            "status": "invalid",
            "calls": 2,
            "unknown_fields": ["cache", "input", "output"],
            "diagnostics": ["invalid_input", "invalid_output"],
        },
    )
    validated_invalid = Trajectory.model_validate(invalid_atif, strict=True)
    assert validated_invalid.final_metrics is not None
    assert validated_invalid.final_metrics.total_prompt_tokens is None
    assert validated_invalid.final_metrics.total_cached_tokens is None
    assert validated_invalid.final_metrics.total_completion_tokens is None
    assert validated_invalid.final_metrics.extra is not None
    assert validated_invalid.final_metrics.extra["token_usage_status"] == "invalid"
    assert validated_invalid.final_metrics.extra["unknown_fields"] == ["cache", "input", "output"]
    assert "uncached_input_tokens" not in validated_invalid.final_metrics.extra
    assert "total_tokens" not in validated_invalid.final_metrics.extra

    # 2. legacy_bridge_inclusive_input with Rust exclusive input=500, cache=1500, cumulative_prompt=2000:
    # total_prompt_tokens must be 2000 (>= total_cached_tokens=1500), never 500 < 1500.
    legacy_bridge_event = {
        "type": "token_usage_observation",
        "turn": 1,
        "schema": "legacy_bridge_inclusive_input",
        "status": "complete",
        "unknown_fields": [],
        "diagnostics": [],
        "usage": {"input": 500, "cache": 1500, "output": 100},
        "cumulative_usage": {"input": 500, "cache": 1500, "output": 100},
        "prompt_tokens": 2000,
        "cached_tokens": 1500,
        "completion_tokens": 100,
        "total_tokens": 2100,
        "cumulative_prompt_tokens": 2000,
        "cumulative_cached_tokens": 1500,
        "cumulative_completion_tokens": 100,
        "cumulative_total_tokens": 2100,
    }
    legacy_atif = adapter._build_atif_trajectory(
        [],
        [legacy_bridge_event],
        token_usage={"input": 500, "cache": 1500, "output": 100},
        token_usage_observation={
            "schema": "legacy",
            "status": "complete",
            "calls": 1,
            "unknown_fields": [],
            "diagnostics": [],
        },
    )
    validated_legacy = Trajectory.model_validate(legacy_atif, strict=True)
    assert validated_legacy.final_metrics is not None
    assert validated_legacy.final_metrics.total_prompt_tokens == 2000
    assert validated_legacy.final_metrics.total_cached_tokens == 1500
    assert validated_legacy.final_metrics.total_completion_tokens == 100
    assert (
        validated_legacy.final_metrics.total_prompt_tokens
        >= validated_legacy.final_metrics.total_cached_tokens
    )
    assert validated_legacy.final_metrics.extra is not None
    assert validated_legacy.final_metrics.extra["total_tokens"] == 2100
    assert "uncached_input_tokens" not in validated_legacy.final_metrics.extra

    # 3. legacy_bridge_inclusive_input without cumulative_prompt_tokens falls back to input + cache.
    legacy_bridge_no_raw = {
        "type": "token_usage_observation",
        "turn": 1,
        "schema": "legacy_bridge_inclusive_input",
        "status": "complete",
        "unknown_fields": [],
        "diagnostics": [],
        "usage": {"input": 500, "cache": 1500, "output": 100},
        "cumulative_usage": {"input": 500, "cache": 1500, "output": 100},
    }
    legacy_fallback_atif = adapter._build_atif_trajectory(
        [],
        [legacy_bridge_no_raw],
        token_usage={"input": 500, "cache": 1500, "output": 100},
        token_usage_observation={
            "schema": "legacy",
            "status": "complete",
            "calls": 1,
            "unknown_fields": [],
            "diagnostics": [],
        },
    )
    validated_fallback = Trajectory.model_validate(legacy_fallback_atif, strict=True)
    assert validated_fallback.final_metrics is not None
    assert validated_fallback.final_metrics.total_prompt_tokens == 2000
    assert validated_fallback.final_metrics.total_cached_tokens == 1500


def test_concurrent_live_append_and_cancelled_snapshot_never_tears_across_turns(
    tmp_path: Path,
) -> None:
    import threading

    agent_dir = tmp_path / "thread_safe_snapshot"
    adapter = HLWorkerHarborAgent(logs_dir=agent_dir, model_name="MiniMax-M4")
    run_id = "run-concurrent-snapshot"
    live_path = adapter._reset_live_trajectory(run_id)

    registry, _, _ = _build_registry()
    agent = HLAgent(tool_registry=registry)
    agent._initialize_run_state("Run task", {"task_id": "race-task"})
    agent.trajectory_event_sink = adapter._live_trajectory_sink(live_path, run_id)

    # Expected cumulative state after each turn k (1..=40).
    # Turns 1..20 are complete; Turn 21 drops input/cache (incomplete), continuing output only.
    expected_by_calls: dict[int, tuple[dict[str, int], str, int, int]] = {}
    events_to_emit: list[dict] = []
    cum_in, cum_cache, cum_out, cum_prompt, cum_reason = 0, 0, 0, 0, 0
    for turn in range(1, 41):
        cum_out += 10
        cum_prompt += 100
        cum_reason += 5
        if turn <= 20:
            cum_in += 20
            cum_cache += 80
            cum_usage = {"input": cum_in, "cache": cum_cache, "output": cum_out}
            ev = {
                "type": "token_usage_observation",
                "turn": turn,
                "schema": USAGE_SCHEMA,
                "status": "complete",
                "unknown_fields": [],
                "diagnostics": [],
                "usage": {"input": 20, "cache": 80, "output": 10},
                "cumulative_usage": dict(cum_usage),
                "prompt_tokens": 100,
                "cached_tokens": 80,
                "completion_tokens": 10,
                "reasoning_tokens": 5,
                "total_tokens": 110,
                "cumulative_prompt_tokens": cum_prompt,
                "cumulative_cached_tokens": cum_cache,
                "cumulative_completion_tokens": cum_out,
                "cumulative_reasoning_tokens": cum_reason,
                "cumulative_total_tokens": cum_prompt + cum_out,
            }
            expected_by_calls[turn] = (cum_usage, "complete", cum_prompt, cum_reason)
        else:
            cum_usage = {"output": cum_out}
            ev = {
                "type": "token_usage_observation",
                "turn": turn,
                "schema": USAGE_SCHEMA,
                "status": "incomplete",
                "unknown_fields": ["input", "cache"],
                "diagnostics": ["missing_cache"],
                "usage": {"output": 10},
                "cumulative_usage": dict(cum_usage),
                "prompt_tokens": 100,
                "completion_tokens": 10,
                "reasoning_tokens": 5,
                "total_tokens": 110,
                "cumulative_prompt_tokens": cum_prompt,
                "cumulative_completion_tokens": cum_out,
                "cumulative_reasoning_tokens": cum_reason,
                "cumulative_total_tokens": cum_prompt + cum_out,
            }
            expected_by_calls[turn] = (cum_usage, "incomplete", cum_prompt, cum_reason)
        events_to_emit.append(ev)

    writer_done = threading.Event()
    errors: list[BaseException] = []

    def writer() -> None:
        try:
            for ev in events_to_emit:
                agent.turn_count = ev["turn"]
                agent._append_trajectory(ev)
        except BaseException as exc:  # pragma: no cover - surfaced in assertion
            errors.append(exc)
        finally:
            writer_done.set()

    def reader() -> None:
        try:
            while not writer_done.is_set():
                usage, obs = agent.snapshot_live_usage_state()
                if obs is None:
                    assert usage == {}
                else:
                    calls = obs["calls"]
                    exp_usage, exp_status, _, _ = expected_by_calls[calls]
                    assert usage == exp_usage, f"torn usage at calls={calls}: {usage} != {exp_usage}"
                    assert obs["status"] == exp_status

                ctx = SimpleNamespace()
                adapter._snapshot_cancelled_metrics(agent, ctx, run_id, "race-task")
                ctx_obs = ctx.metadata.get("token_usage_observation")
                if isinstance(ctx_obs, dict):
                    calls = ctx_obs["calls"]
                    exp_usage, exp_status, exp_prompt, exp_reason = expected_by_calls[calls]
                    assert ctx.n_input_tokens == exp_usage.get("input")
                    assert ctx.n_cache_tokens == exp_usage.get("cache")
                    assert ctx.n_output_tokens == exp_usage.get("output")
                    assert ctx_obs["status"] == exp_status
                    atif = Trajectory.model_validate(
                        json.loads((agent_dir / "trajectory.json").read_text(encoding="utf-8")),
                        strict=True,
                    )
                    assert atif.final_metrics is not None
                    assert atif.final_metrics.extra is not None
                    assert atif.final_metrics.extra["calls"] == calls
                    assert atif.final_metrics.total_prompt_tokens == exp_prompt
                    assert atif.final_metrics.total_completion_tokens == exp_usage["output"]
                    assert atif.final_metrics.extra["reasoning_tokens"] == exp_reason
                    assert atif.final_metrics.extra["total_tokens"] == exp_prompt + exp_usage["output"]

                adapter._flush_live_atif_best_effort(agent, run_id)
        except BaseException as exc:  # pragma: no cover - surfaced in assertion
            errors.append(exc)

    t_writer = threading.Thread(target=writer, daemon=True)
    t_reader = threading.Thread(target=reader, daemon=True)
    t_writer.start()
    t_reader.start()
    t_writer.join(timeout=15)
    t_reader.join(timeout=15)
    assert not t_writer.is_alive(), "writer thread deadlocked"
    assert not t_reader.is_alive(), "reader thread deadlocked"
    assert errors == []


def test_bash_amp_redirection_triggers_and_shell_comments_do_not_trigger_checkpoint(
    worker_binary: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HL_WORKER_RUST_BIN", str(worker_binary))

    # 1. Read-only commands with unquoted # comments containing `->` / `>` and non-file >& must not trigger.
    registry1, _, _ = _build_registry()
    readonly_commands = [
        "ls -la # inspect A -> B",
        "# check count > 0\ngit status",
        "ls -la;# note > /tmp/fake",
        "echo status >& /dev/null",
        "echo status >&2",
        "echo status >&-",
    ]
    script1 = [
        _llm_response(
            [("bash", {"command": cmd})],
            _usage_payload(prompt_tokens=100, cached_tokens=80, completion_tokens=10),
        )
        for cmd in readonly_commands
    ]
    script1.append(
        _llm_response(
            [("done", {"summary": "done"})],
            _usage_payload(prompt_tokens=100, cached_tokens=80, completion_tokens=10),
        )
    )
    monkeypatch.setattr("bench.agent.litellm.completion", lambda **_kw: script1.pop(0))
    agent1 = HLAgent(tool_registry=registry1)
    agent1.verification_checkpoint_min_tool_calls = 2
    res1 = agent1.run("Inspect code", {"task_id": "comment-readonly"})
    assert [e for e in res1.trajectory if e.get("type") == "verification_checkpoint"] == []

    # 2. Bash >&file, >& file, and non-comment foo#bar > file DO mark workspace mutations.
    registry2, _, _ = _build_registry()
    mutating_commands = [
        "echo hi >& /app/out.log",
        "echo hi >&/app/out.log",
        "echo foo#bar > /tmp/out",
    ]
    script2 = [
        _llm_response(
            [("bash", {"command": cmd})],
            _usage_payload(prompt_tokens=100, cached_tokens=80, completion_tokens=10),
        )
        for cmd in mutating_commands
    ]
    script2.append(
        _llm_response(
            [("done", {"summary": "done"})],
            _usage_payload(prompt_tokens=100, cached_tokens=80, completion_tokens=10),
        )
    )
    monkeypatch.setattr("bench.agent.litellm.completion", lambda **_kw: script2.pop(0))
    agent2 = HLAgent(tool_registry=registry2)
    agent2.verification_checkpoint_min_tool_calls = 2
    agent2.verification_checkpoint_cooldown_turns = 2
    res2 = agent2.run("Generate files", {"task_id": "amp-redirect-mutates"})
    checkpoints2 = [e for e in res2.trajectory if e.get("type") == "verification_checkpoint"]
    assert len(checkpoints2) >= 1


def test_rust_bridge_legacy_cache_exceeds_input_and_invalid_details_gating(
    worker_binary: Path,
) -> None:
    proc = subprocess.Popen(
        [str(worker_binary)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        start_req = {
            "type": "start",
            "request": {
                "task_instruction": "Finish",
                "task_context": {"task_id": "legacy-cache-gt-input"},
                "initial_messages": [],
                "initial_trajectory": [],
                "tool_schemas": [],
                "max_turns_audit": 0,
                "model_used": "test-model",
                "todo_items": [],
                "verification_command": "",
                "prompt_policy": {"tool_descriptions": ""},
                "thresholds": {
                    "compaction_char_threshold": 120000,
                    "verification_checkpoint_turns": [],
                    "verification_checkpoint_cooldown_turns": 4,
                    "verification_checkpoint_max": 4,
                    "verification_checkpoint_min_tool_calls": 4,
                    "no_progress_checkpoint_tool_calls": 12,
                    "no_progress_checkpoint_cooldown_turns": 8,
                    "no_progress_checkpoint_max": 2,
                    "late_no_progress_turn_percent": 70,
                    "stalled_tool_loop_calls": 20,
                    "stalled_tool_loop_cooldown_turns": 8,
                    "stalled_tool_loop_max": 2,
                    "deliverable_checkpoint_min_tool_calls": 8,
                    "deliverable_checkpoint_cooldown_turns": 8,
                    "deliverable_checkpoint_max": 2,
                    "empty_response_recovery_limit": 3,
                    "ephemeral_tool_output_max_chars": 4000,
                    "ephemeral_tool_output_keep_recent": 4,
                },
            },
        }
        proc.stdin.write(json.dumps(start_req) + "\n")
        proc.stdin.flush()

        obs_events: list[dict] = []
        final_result: dict | None = None
        llm_calls = 0
        for line in proc.stdout:
            event = json.loads(line)
            if event.get("type") == "llm_request":
                llm_calls += 1
                assert llm_calls <= 2, "unexpected extra llm_request from Rust worker"
                # Legacy (!canonical) response with impossible cache > input and numeric usage_details.
                proc.stdin.write(
                    json.dumps(
                        {
                            "type": "llm_response",
                            "payload": {
                                "message": {
                                    "content": "",
                                    "reasoning_content": None,
                                    "tool_calls": [
                                        {
                                            "id": "tc_done",
                                            "name": "done",
                                            "arguments": json.dumps({"summary": "all done"}),
                                        }
                                    ],
                                },
                                "usage": {
                                    "prompt_tokens": 100,
                                    "cache_read_input_tokens": 150,
                                    "completion_tokens": 20,
                                },
                                "usage_observation": None,
                                "usage_details": {
                                    "prompt_tokens": 100,
                                    "cached_tokens": 150,
                                    "completion_tokens": 20,
                                },
                            },
                        }
                    )
                    + "\n"
                )
                proc.stdin.flush()
            elif event.get("type") == "tool_request":
                proc.stdin.write(
                    json.dumps(
                        {
                            "type": "tool_response",
                            "payload": {
                                "success": True,
                                "output": "done",
                                "error": "",
                                "duration_ms": 0.0,
                                "metadata": {},
                            },
                        }
                    )
                    + "\n"
                )
                proc.stdin.flush()
            elif event.get("type") == "trajectory_event":
                inner = event.get("event") or {}
                if inner.get("type") == "token_usage_observation":
                    obs_events.append(inner)
            elif event.get("type") == "final":
                final_result = event.get("result")
                break
        proc.wait(timeout=5)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)

    assert final_result is not None
    assert len(obs_events) == 1
    ev = obs_events[0]
    assert ev["schema"] == "legacy_bridge_inclusive_input"
    assert ev["status"] == "invalid"
    assert "cache_exceeds_input" in ev["diagnostics"]
    assert "prompt_tokens" not in ev
    assert "cumulative_prompt_tokens" not in ev
    assert "cached_tokens" not in ev
    assert "cumulative_cached_tokens" not in ev
    assert ev["completion_tokens"] == 20
    assert ev["usage"] == {"output": 20}
    assert final_result["token_usage"] == {"output": 20}


# ─────────────────────────────────────────────────────────────────────────────
# Live-Fix Review Round 2 regressions (#75-1, #75-3)
# ─────────────────────────────────────────────────────────────────────────────


def test_recover_usage_from_atif_legacy_provenance_fails_closed_and_preserves_metadata(
    tmp_path: Path,
) -> None:
    """Finding #75-1: legacy-schema ATIF final_metrics must never fall through to steps."""
    adapter = HLWorkerHarborAgent(logs_dir=tmp_path / "atif_r2_legacy", model_name="MiniMax-M4")

    # Exact #75-1 repro: 2-turn legacy_bridge_inclusive_input run where Turn 1 is valid
    # (60/40/20) and Turn 2 is invalid (cache_exceeds_input + invalid_or_conflicting_output)
    # with explicit token_usage={}.
    turn1_obs = {
        "type": "token_usage_observation",
        "turn": 1,
        "schema": "legacy_bridge_inclusive_input",
        "status": "complete",
        "unknown_fields": [],
        "diagnostics": [],
        "usage": {"input": 60, "cache": 40, "output": 20},
        "cumulative_usage": {"input": 60, "cache": 40, "output": 20},
        "prompt_tokens": 100,
        "cached_tokens": 40,
        "completion_tokens": 20,
        "total_tokens": 120,
        "cumulative_prompt_tokens": 100,
        "cumulative_cached_tokens": 40,
        "cumulative_completion_tokens": 20,
        "cumulative_total_tokens": 120,
    }
    turn1_tool = {
        "type": "tool_call",
        "turn": 1,
        "tool": "bash",
        "args": {"command": "echo turn1"},
        "output": "turn1",
        "success": True,
    }
    turn2_invalid_obs = {
        "type": "token_usage_observation",
        "turn": 2,
        "schema": "legacy_bridge_inclusive_input",
        "status": "invalid",
        "unknown_fields": ["input", "cache", "output"],
        "diagnostics": ["cache_exceeds_input", "invalid_or_conflicting_output"],
        "usage": {},
        "cumulative_usage": {},
    }
    turn2_tool = {
        "type": "tool_call",
        "turn": 2,
        "tool": "done",
        "args": {"summary": "done"},
        "output": "done",
        "success": True,
    }
    atif = adapter._build_atif_trajectory(
        [],
        [turn1_obs, turn1_tool, turn2_invalid_obs, turn2_tool],
        token_usage={},
    )
    validated = Trajectory.model_validate(atif, strict=True)
    assert validated.final_metrics is not None
    assert validated.final_metrics.total_prompt_tokens is None
    assert validated.final_metrics.total_cached_tokens is None
    assert validated.final_metrics.total_completion_tokens is None
    assert validated.final_metrics.extra is not None
    assert validated.final_metrics.extra["token_usage_schema"] == "legacy"
    assert validated.final_metrics.extra["token_usage_status"] == "invalid"
    assert validated.final_metrics.extra["unknown_fields"] == ["cache", "input", "output"]
    # Confirm Turn 1 step metrics exist on steps (the trap that previously caused fail-open).
    assert any(
        step.source == "agent" and step.metrics is not None and step.metrics.prompt_tokens == 100
        for step in validated.steps
    )

    recovered, obs = recover_usage_from_trajectory([], atif_doc=atif)
    assert recovered == {}
    assert obs == {
        "schema": "legacy",
        "status": "invalid",
        "unknown_fields": ["cache", "input", "output"],
        "diagnostics": ["cache_exceeds_input", "invalid_or_conflicting_output"],
        "recovered_from": "trajectory.json",
        "calls": 2,
    }

    # Non-empty legacy final_metrics must respect unknown_fields and preserve status/diagnostics/calls.
    legacy_incomplete_atif = {
        "schema_version": "ATIF-v1.4",
        "session_id": "s-legacy-incomplete",
        "agent": {"name": "hl-worker", "version": "0.1.0"},
        "steps": [
            {
                "step_id": 1,
                "source": "agent",
                "message": "tool_call:bash",
                "metrics": {
                    "prompt_tokens": 300,
                    "cached_tokens": 100,
                    "completion_tokens": 50,
                },
            }
        ],
        "final_metrics": {
            "total_steps": 1,
            "total_prompt_tokens": 300,
            "total_completion_tokens": 50,
            "extra": {
                "token_usage_schema": "legacy",
                "token_usage_status": "incomplete",
                "unknown_fields": ["cache", "input"],
                "diagnostics": ["missing_cache"],
                "calls": 2,
            },
        },
    }
    Trajectory.model_validate(legacy_incomplete_atif, strict=True)
    inc_usage, inc_obs = recover_usage_from_trajectory([], atif_doc=legacy_incomplete_atif)
    assert inc_usage == {"output": 50}
    assert inc_obs == {
        "schema": "legacy",
        "status": "incomplete",
        "unknown_fields": ["cache", "input"],
        "diagnostics": ["missing_cache"],
        "recovered_from": "trajectory.json",
        "calls": 2,
    }

    # Legacy partial invalid (output valid, input/cache invalid) preserves invalid status & diagnostics.
    legacy_partial_invalid_atif = {
        "schema_version": "ATIF-v1.4",
        "session_id": "s-legacy-partial-invalid",
        "agent": {"name": "hl-worker", "version": "0.1.0"},
        "steps": [],
        "final_metrics": {
            "total_steps": 1,
            "total_completion_tokens": 50,
            "extra": {
                "token_usage_schema": "legacy",
                "token_usage_status": "invalid",
                "unknown_fields": ["cache", "input"],
                "diagnostics": ["cache_exceeds_input"],
                "calls": 2,
            },
        },
    }
    part_usage, part_obs = recover_usage_from_trajectory([], atif_doc=legacy_partial_invalid_atif)
    assert part_usage == {"output": 50}
    assert part_obs == {
        "schema": "legacy",
        "status": "invalid",
        "unknown_fields": ["cache", "input"],
        "diagnostics": ["cache_exceeds_input"],
        "recovered_from": "trajectory.json",
        "calls": 2,
    }

    # Legacy complete preserves status="complete" while keeping schema="legacy" (no v1 upgrade).
    legacy_complete_atif = {
        "schema_version": "ATIF-v1.4",
        "session_id": "s-legacy-complete",
        "agent": {"name": "hl-worker", "version": "0.1.0"},
        "steps": [],
        "final_metrics": {
            "total_steps": 1,
            "total_prompt_tokens": 2000,
            "total_cached_tokens": 1500,
            "total_completion_tokens": 100,
            "extra": {
                "token_usage_schema": "legacy",
                "token_usage_status": "complete",
                "unknown_fields": [],
                "diagnostics": [],
                "calls": 1,
            },
        },
    }
    comp_usage, comp_obs = recover_usage_from_trajectory([], atif_doc=legacy_complete_atif)
    assert comp_usage == {"output": 100, "cache": 1500, "input": 500}
    assert comp_obs == {
        "schema": "legacy",
        "status": "complete",
        "unknown_fields": [],
        "diagnostics": [],
        "recovered_from": "trajectory.json",
        "calls": 1,
    }

    # Explicit token_usage_status alone (without token_usage_schema) also fails closed without steps fallback.
    status_only_atif = {
        "schema_version": "ATIF-v1.4",
        "session_id": "s-status-only",
        "agent": {"name": "hl-worker", "version": "0.1.0"},
        "steps": [
            {
                "step_id": 1,
                "source": "agent",
                "message": "tool_call:bash",
                "metrics": {"prompt_tokens": 100, "cached_tokens": 40, "completion_tokens": 20},
            }
        ],
        "final_metrics": {
            "total_steps": 1,
            "extra": {
                "token_usage_status": "unknown",
                "unknown_fields": ["cache", "input", "output"],
                "diagnostics": ["provider_unknown"],
            },
        },
    }
    st_usage, st_obs = recover_usage_from_trajectory([], atif_doc=status_only_atif)
    assert st_usage == {}
    assert st_obs == {
        "schema": "legacy",
        "status": "unknown",
        "unknown_fields": ["cache", "input", "output"],
        "diagnostics": ["provider_unknown"],
        "recovered_from": "trajectory.json",
    }

    # Generic third-party ATIF with NO Worker provenance still falls back to per-step metrics.
    generic_atif = {
        "schema_version": "ATIF-v1.4",
        "session_id": "s-generic",
        "agent": {"name": "external-agent", "version": "1.0.0"},
        "steps": [
            {
                "step_id": 1,
                "source": "agent",
                "message": "step1",
                "metrics": {"prompt_tokens": 100, "cached_tokens": 40, "completion_tokens": 20},
            }
        ],
        "final_metrics": {"total_steps": 1},
    }
    gen_usage, gen_obs = recover_usage_from_trajectory([], atif_doc=generic_atif)
    assert gen_usage == {"output": 20, "cache": 40, "input": 60}
    assert gen_obs == {
        "schema": "legacy",
        "status": "unknown",
        "unknown_fields": [],
        "diagnostics": [],
        "recovered_from": "trajectory.json",
    }


def test_live_and_final_atif_flushes_match_on_all_fields_unknown_invalid(
    tmp_path: Path,
) -> None:
    """Finding #75-3: live ATIF flush (token_usage=None) matches final flush (token_usage={})."""
    agent_dir = tmp_path / "atif_r2_live_vs_final"
    adapter = HLWorkerHarborAgent(logs_dir=agent_dir, model_name="MiniMax-M4")

    # Exact #75-3 repro: Rust legacy_input_cache_unknown_or_invalid with prompt_tokens=100
    # and missing cache/output (all 3 fields unknown on an invalid observation).
    legacy_missing_ev = {
        "type": "token_usage_observation",
        "turn": 1,
        "schema": "legacy_bridge_inclusive_input",
        "status": "invalid",
        "unknown_fields": ["input", "cache", "output"],
        "diagnostics": ["legacy_input_cache_unknown_or_invalid"],
        "usage": {},
        "cumulative_usage": {},
        "prompt_tokens": 100,
        "cumulative_prompt_tokens": 100,
    }

    live_atif = adapter._build_atif_trajectory([], [legacy_missing_ev], token_usage=None)
    final_atif = adapter._build_atif_trajectory([], [legacy_missing_ev], token_usage={})
    validated_live = Trajectory.model_validate(live_atif, strict=True)
    validated_final = Trajectory.model_validate(final_atif, strict=True)

    assert live_atif["final_metrics"] == final_atif["final_metrics"]
    assert validated_live.final_metrics is not None
    assert validated_live.final_metrics.total_prompt_tokens is None
    assert validated_live.final_metrics.total_cached_tokens is None
    assert validated_live.final_metrics.total_completion_tokens is None
    assert validated_live.final_metrics.extra is not None
    assert validated_live.final_metrics.extra["token_usage_status"] == "invalid"
    assert validated_live.final_metrics.extra["unknown_fields"] == ["cache", "input", "output"]
    assert "total_tokens" not in validated_live.final_metrics.extra
    assert validated_final.final_metrics is not None
    assert validated_final.final_metrics.total_prompt_tokens is None

    # Exercise the real _live_trajectory_sink flush path on disk as well.
    live_path = adapter._reset_live_trajectory("run-r2-live")
    sink = adapter._live_trajectory_sink(live_path, "run-r2-live")
    sink(legacy_missing_ev)
    on_disk_atif = json.loads((agent_dir / "trajectory.json").read_text(encoding="utf-8"))
    Trajectory.model_validate(on_disk_atif, strict=True)
    assert on_disk_atif["final_metrics"] == final_atif["final_metrics"]
    assert "total_prompt_tokens" not in on_disk_atif["final_metrics"]

    # Also verify v1 schema with generic invalid diagnostic (not in input_invalid_markers).
    generic_invalid_v1_ev = {
        "type": "token_usage_observation",
        "turn": 1,
        "schema": USAGE_SCHEMA,
        "status": "invalid",
        "unknown_fields": ["input", "cache", "output"],
        "diagnostics": ["provider_usage_invalid"],
        "usage": {},
        "cumulative_usage": {},
        "prompt_tokens": 100,
        "cumulative_prompt_tokens": 100,
    }
    v1_live = adapter._build_atif_trajectory([], [generic_invalid_v1_ev], token_usage=None)
    v1_final = adapter._build_atif_trajectory([], [generic_invalid_v1_ev], token_usage={})
    Trajectory.model_validate(v1_live, strict=True)
    assert v1_live["final_metrics"] == v1_final["final_metrics"]
    assert "total_prompt_tokens" not in v1_live["final_metrics"]


# ─────────────────────────────────────────────────────────────────────────────
# Live-Fix Review Round 3 regressions (#81-1, #81 defensive note)
# ─────────────────────────────────────────────────────────────────────────────


def test_cancelled_and_partial_atif_writes_preserve_trajectory_fallback_with_snapshot(
    tmp_path: Path,
) -> None:
    """Finding #81-1: _append_metrics_snapshot must not block agent/result.trajectory fallback."""
    usage_obs = {
        "type": "token_usage_observation",
        "turn": 1,
        "schema": USAGE_SCHEMA,
        "status": "incomplete",
        "unknown_fields": ["cache", "input"],
        "diagnostics": ["missing_cache"],
        "usage": {"output": 50},
        "cumulative_usage": {"output": 50},
        "prompt_tokens": 1000,
        "completion_tokens": 50,
        "reasoning_tokens": 30,
        "total_tokens": 1050,
        "cumulative_prompt_tokens": 1000,
        "cumulative_completion_tokens": 50,
        "cumulative_reasoning_tokens": 30,
        "cumulative_total_tokens": 1050,
    }
    tool_call_1 = {
        "type": "tool_call",
        "turn": 1,
        "tool": "bash",
        "args": {"command": "echo step1"},
        "output": "step1",
        "success": True,
    }
    tool_call_2 = {
        "type": "tool_call",
        "turn": 2,
        "tool": "bash",
        "args": {"command": "echo step2"},
        "output": "step2",
        "success": True,
    }
    live_obs_summary = {
        "schema": USAGE_SCHEMA,
        "status": "incomplete",
        "unknown_fields": ["cache", "input"],
        "diagnostics": ["missing_cache"],
        "calls": 1,
    }

    # Case 1: _snapshot_cancelled_metrics with empty _live_events falls back to agent.trajectory
    # AND includes the appended worker_metrics_snapshot event.
    cancel_dir = tmp_path / "r3_cancel_fallback"
    adapter = HLWorkerHarborAgent(logs_dir=cancel_dir, model_name="MiniMax-M4")
    run_id = "run-r3-cancel-fallback"
    adapter._reset_live_trajectory(run_id)
    assert adapter._live_events == []

    agent = SimpleNamespace(
        _model_requests_observed=True,
        turn_count=1,
        token_usage={"output": 50},
        live_token_usage_observation=lambda: dict(live_obs_summary),
        tool_call_history=[tool_call_1],
        trajectory=[usage_obs, tool_call_1],
    )
    context = SimpleNamespace()
    adapter._snapshot_cancelled_metrics(agent, context, run_id, "r3-cancel-task")

    cancel_atif = json.loads((cancel_dir / "trajectory.json").read_text(encoding="utf-8"))
    validated_cancel = Trajectory.model_validate(cancel_atif, strict=True)
    assert validated_cancel.final_metrics is not None
    assert validated_cancel.final_metrics.total_steps == 3
    assert [
        (step.source, step.extra.get("event_type") if step.extra else None)
        for step in validated_cancel.steps
    ] == [
        ("system", "token_usage_observation"),
        ("agent", "tool_call"),
        ("system", "worker_metrics_snapshot"),
    ]
    agent_step = validated_cancel.steps[1]
    assert agent_step.metrics is not None
    assert agent_step.metrics.prompt_tokens == 1000
    assert agent_step.metrics.completion_tokens == 50
    assert agent_step.metrics.extra == {"reasoning_tokens": 30, "total_tokens": 1050}
    assert validated_cancel.final_metrics.total_prompt_tokens == 1000
    assert validated_cancel.final_metrics.total_completion_tokens == 50
    assert validated_cancel.final_metrics.extra is not None
    assert validated_cancel.final_metrics.extra["reasoning_tokens"] == 30
    assert validated_cancel.final_metrics.extra["total_tokens"] == 1050

    # Case 1b: Follow-up late _publish_worker_result(..., partial=True) when _live_events contains
    # ONLY the prior worker_metrics_snapshot still falls back to result.trajectory without dropping it.
    late_result = TrialResult(
        trial_id="r3-late",
        task_id="r3-cancel-task",
        task_domain=TaskDomain.SOFTWARE_ENGINEERING,
        task_difficulty=TaskDifficulty.EASY,
        status=TrialStatus.TIMEOUT,
        turn_count=2,
        tool_calls=[tool_call_1, tool_call_2],
        trajectory=[usage_obs, tool_call_1, tool_call_2],
        token_usage={"output": 50},
        metadata={
            "worker_metrics_observation": {"schema": "worker_metrics_v1", "status": "partial"},
            "token_usage_observation": dict(live_obs_summary),
        },
    )
    adapter._publish_worker_result(late_result, context, run_id, partial=True)
    late_atif = json.loads((cancel_dir / "trajectory.json").read_text(encoding="utf-8"))
    validated_late = Trajectory.model_validate(late_atif, strict=True)
    assert validated_late.final_metrics is not None
    assert [
        (step.source, step.extra.get("event_type") if step.extra else None)
        for step in validated_late.steps
    ] == [
        ("system", "token_usage_observation"),
        ("agent", "tool_call"),
        ("agent", "tool_call"),
        ("system", "worker_metrics_snapshot"),
        ("system", "worker_metrics_snapshot"),
    ]
    assert validated_late.final_metrics.total_prompt_tokens == 1000
    assert validated_late.final_metrics.extra is not None
    assert validated_late.final_metrics.extra["reasoning_tokens"] == 30
    assert validated_late.final_metrics.extra["total_tokens"] == 1050

    # Case 2: Direct _publish_worker_result(..., partial=True) with empty _live_events falls back
    # to result.trajectory AND includes the appended worker_metrics_snapshot event.
    partial_dir = tmp_path / "r3_partial_fallback"
    adapter2 = HLWorkerHarborAgent(logs_dir=partial_dir, model_name="MiniMax-M4")
    run_id2 = "run-r3-partial-fallback"
    adapter2._reset_live_trajectory(run_id2)
    assert adapter2._live_events == []

    partial_result = TrialResult(
        trial_id="r3-partial",
        task_id="r3-partial-task",
        task_domain=TaskDomain.SOFTWARE_ENGINEERING,
        task_difficulty=TaskDifficulty.EASY,
        status=TrialStatus.TIMEOUT,
        turn_count=1,
        tool_calls=[tool_call_1],
        trajectory=[usage_obs, tool_call_1],
        token_usage={"output": 50},
        metadata={
            "worker_metrics_observation": {"schema": "worker_metrics_v1", "status": "partial"},
            "token_usage_observation": dict(live_obs_summary),
        },
    )
    adapter2._publish_worker_result(
        partial_result, SimpleNamespace(metadata=None), run_id2, partial=True
    )

    partial_atif = json.loads((partial_dir / "trajectory.json").read_text(encoding="utf-8"))
    validated_partial = Trajectory.model_validate(partial_atif, strict=True)
    assert validated_partial.final_metrics is not None
    assert validated_partial.final_metrics.total_steps == 3
    assert [
        (step.source, step.extra.get("event_type") if step.extra else None)
        for step in validated_partial.steps
    ] == [
        ("system", "token_usage_observation"),
        ("agent", "tool_call"),
        ("system", "worker_metrics_snapshot"),
    ]
    assert validated_partial.final_metrics.total_prompt_tokens == 1000
    assert validated_partial.final_metrics.total_completion_tokens == 50
    assert validated_partial.final_metrics.extra is not None
    assert validated_partial.final_metrics.extra["reasoning_tokens"] == 30
    assert validated_partial.final_metrics.extra["total_tokens"] == 1050

    # Case 3: Streaming run with existing live worker events preserves _live_events without duplicating.
    stream_dir = tmp_path / "r3_streaming_normal"
    adapter3 = HLWorkerHarborAgent(logs_dir=stream_dir, model_name="MiniMax-M4")
    run_id3 = "run-r3-streaming"
    live_path3 = adapter3._reset_live_trajectory(run_id3)
    sink3 = adapter3._live_trajectory_sink(live_path3, run_id3)
    sink3(usage_obs)
    sink3(tool_call_1)
    adapter3._snapshot_cancelled_metrics(agent, SimpleNamespace(), run_id3, "r3-stream-task")
    stream_atif = json.loads((stream_dir / "trajectory.json").read_text(encoding="utf-8"))
    validated_stream = Trajectory.model_validate(stream_atif, strict=True)
    assert validated_stream.final_metrics is not None
    assert validated_stream.final_metrics.total_steps == 3
    assert [
        (step.source, step.extra.get("event_type") if step.extra else None)
        for step in validated_stream.steps
    ] == [
        ("system", "token_usage_observation"),
        ("agent", "tool_call"),
        ("system", "worker_metrics_snapshot"),
    ]


def test_recover_usage_from_observation_events_invalid_with_empty_unknown_fields_taints_all_fields() -> None:
    """#81 defensive note: status='invalid' with unknown_fields=[] must taint input/cache/output."""
    malformed_invalid = {
        "type": "token_usage_observation",
        "turn": 1,
        "schema": USAGE_SCHEMA,
        "status": "invalid",
        "unknown_fields": [],
        "diagnostics": ["malformed_provider_payload"],
        "usage": {"input": 100, "cache": 50, "output": 20},
        "cumulative_usage": {"input": 100, "cache": 50, "output": 20},
        "prompt_tokens": 150,
        "cached_tokens": 50,
        "completion_tokens": 20,
    }
    usage_single, obs_single = recover_usage_from_trajectory([malformed_invalid])
    assert usage_single == {}
    assert obs_single == {
        "schema": USAGE_SCHEMA,
        "status": "invalid",
        "calls": 1,
        "unknown_fields": ["cache", "input", "output"],
        "diagnostics": ["malformed_provider_payload"],
        "recovered_from": "trajectory.jsonl",
    }

    # Multi-turn: a prior complete turn followed by status='invalid' & unknown_fields=[] must
    # fail closed on all three fields rather than summing numeric `usage` from the invalid turn.
    valid_turn1 = {
        "type": "token_usage_observation",
        "turn": 1,
        "schema": USAGE_SCHEMA,
        "status": "complete",
        "unknown_fields": [],
        "diagnostics": [],
        "usage": {"input": 100, "cache": 50, "output": 20},
        "cumulative_usage": {"input": 100, "cache": 50, "output": 20},
    }
    malformed_turn2 = {**malformed_invalid, "turn": 2}
    usage_multi, obs_multi = recover_usage_from_trajectory([valid_turn1, malformed_turn2])
    assert usage_multi == {}
    assert obs_multi == {
        "schema": USAGE_SCHEMA,
        "status": "invalid",
        "calls": 2,
        "unknown_fields": ["cache", "input", "output"],
        "diagnostics": ["malformed_provider_payload"],
        "recovered_from": "trajectory.jsonl",
    }

    # Control: status='invalid' with explicit partial unknown_fields=['input', 'cache'] still
    # preserves known valid output counts.
    partial_invalid_turn2 = {
        "type": "token_usage_observation",
        "turn": 2,
        "schema": USAGE_SCHEMA,
        "status": "invalid",
        "unknown_fields": ["input", "cache"],
        "diagnostics": ["cache_exceeds_input"],
        "usage": {"output": 15},
    }
    usage_partial, obs_partial = recover_usage_from_trajectory(
        [valid_turn1, partial_invalid_turn2]
    )
    assert usage_partial == {"output": 35}
    assert obs_partial == {
        "schema": USAGE_SCHEMA,
        "status": "invalid",
        "calls": 2,
        "unknown_fields": ["cache", "input"],
        "diagnostics": ["cache_exceeds_input"],
        "recovered_from": "trajectory.jsonl",
    }
