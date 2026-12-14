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
from bench.usage import USAGE_SCHEMA
from bench.worker_metrics import extract_trial_exclusive_usage
from harness.tools.base import ToolDef, ToolResult, ToolSchema
from harness.tools.done import DoneTool
from harness.tools.registry import ToolRegistry
from harness.tools.todo import TodoReadTool, TodoStore
from hl import submission_evidence as evidence
from hl.types import TrialStatus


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
