"""Regression tests for issues #172, #181, #182, #183, #184, #194, #201, #202, #203."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import litellm
import pytest

from bench._canonical_harbor_glob import _HARBOR_GLOB_PYTHON
from bench._harbor_glob_literal_root import _GLOB_FALLBACK_SCRIPT
from bench.agent import HLAgent
from bench.harbor import HarborRunner
from bench.harbor_adapter import HLWorkerHarborAgent, HarborShellTool
from harbor.cli.jobs import parse_kwargs
from harness.context.trajectory_pack import (
    compute_archived_verdict_sha256,
    load_archived_evaluation_receipts,
    replay_archived_trial_directory,
)
from harness.tools.registry import ToolRegistry
from harness.tools.done import DoneTool
from harness.tools.todo import TodoReadTool, TodoStore, TodoWriteTool
from hl.loop import HLLoop
from hl.memory import FileSystemMemory
from hl.types import TaskDifficulty, TaskDomain, TrialResult, TrialStatus
from scripts.audit_roadmap import _check_secret_hygiene
from scripts.run_campaign import HarborLoopRunner
from scripts.run_trial import resolve_agent_config


def _tool_call(call_id: str, name: str, arguments: object) -> SimpleNamespace:
    arg_str = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=arg_str),
    )


def _tool_call_response(tool_calls: list[SimpleNamespace], content: str = "") -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=content,
                    tool_calls=tool_calls,
                )
            )
        ],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


class _LoopbackOpenAIServer:
    def __init__(self) -> None:
        self.requests: list[dict[str, object]] = []
        server_ref = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                body = json.loads(raw)
                server_ref.requests.append({"path": self.path, "body": body})
                if self.path.endswith("/responses"):
                    payload = {
                        "id": "resp_test_1",
                        "object": "response",
                        "created_at": 1700000000,
                        "status": "completed",
                        "model": body.get("model", "gpt-5.5"),
                        "output": [
                            {
                                "type": "message",
                                "id": "msg_1",
                                "role": "assistant",
                                "status": "completed",
                                "content": [{"type": "output_text", "text": "ok"}],
                            }
                        ],
                        "usage": {
                            "input_tokens": 10,
                            "output_tokens": 5,
                            "total_tokens": 15,
                        },
                    }
                else:
                    payload = {
                        "id": "chatcmpl_test_1",
                        "object": "chat.completion",
                        "model": body.get("model", "gpt-5.5"),
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "ok"},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 10,
                            "completion_tokens": 5,
                            "total_tokens": 15,
                        },
                    }
                encoded = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        self._server = HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


def _parse_agent_kwargs_from_argv(argv: list[str]) -> dict[str, object]:
    raw: list[str] = []
    idx = 0
    while idx < len(argv):
        if argv[idx] == "--agent-kwarg" and idx + 1 < len(argv):
            raw.append(argv[idx + 1])
            idx += 2
        else:
            idx += 1
    return parse_kwargs(raw)


# ---------------------------------------------------------------------------
# Issue #172: Preserve explicit worker.api across CLI -> Harbor -> Adapter
# ---------------------------------------------------------------------------


def test_issue_172_explicit_api_surface_survives_cli_harbor_adapter_and_transport(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = _LoopbackOpenAIServer()
    monkeypatch.setenv("TEST_OPENAI_KEY", "sk-test-fake-key-1234567890")
    try:
        models_yaml = tmp_path / "models.yaml"
        models_yaml.write_text(
            f"""
roles:
  worker_resp:
    provider: openai
    base_url: {server.base_url}
    api_key_env: TEST_OPENAI_KEY
    model: gpt-5.5
    api: responses
    reasoning:
      effort: none
  worker_chat:
    provider: openai
    base_url: {server.base_url}
    api_key_env: TEST_OPENAI_KEY
    model: gpt-5.5
    api: chat
    reasoning:
      effort: none
  worker_auto:
    provider: openai
    base_url: {server.base_url}
    api_key_env: TEST_OPENAI_KEY
    model: gpt-5.5
    reasoning:
      effort: none
  worker_prefix:
    provider: openai
    base_url: {server.base_url}
    api_key_env: TEST_OPENAI_KEY
    model: openai/responses/gpt-5.5
    reasoning:
      effort: none
  worker_astra_bad_chat:
    provider: openai
    base_url: {server.base_url}
    api_key_env: TEST_OPENAI_KEY
    model: gpt-6.2-astra
    api: chat
""",
            encoding="utf-8",
        )

        def expand_and_build(role: str, agent_name: str = "hl-worker"):
            parser = argparse.ArgumentParser()
            args = argparse.Namespace(
                agent=agent_name,
                worker_role=role,
                models_config=str(models_yaml),
                env_file=None,
            )
            cfg = resolve_agent_config(args, parser)
            cmd = HarborRunner().build_command("demo-task", cfg, jobs_dir=tmp_path / "jobs")
            ak = _parse_agent_kwargs_from_argv(cmd.argv)
            return cfg, cmd, ak

        # 1) Explicit api: responses -> POST /v1/responses, never chat.
        cfg_resp, cmd_resp, ak_resp = expand_and_build("worker_resp")
        assert cfg_resp["api"] == "responses"
        assert ak_resp["api"] == "responses"
        # Infra retry reusing the same agent_config keeps the exact same api pin.
        cmd_retry = HarborRunner().build_command("demo-task", cfg_resp, jobs_dir=tmp_path / "jobs")
        assert _parse_agent_kwargs_from_argv(cmd_retry.argv)["api"] == "responses"

        adapter_resp = HLWorkerHarborAgent(
            logs_dir=tmp_path / "logs_resp",
            model_name=str(cfg_resp["model"]),
            **ak_resp,
        )
        worker_resp = adapter_resp._build_agent(ToolRegistry())
        assert worker_resp.role_config is not None
        assert worker_resp.role_config.api == "responses"
        server.requests.clear()
        litellm.completion(
            **worker_resp.role_config.litellm_kwargs(),
            messages=[{"role": "user", "content": "hi"}],
        )
        assert len(server.requests) == 1
        assert server.requests[0]["path"] == "/v1/responses"
        assert server.requests[0]["body"]["model"] == "gpt-5.5"

        # 2) Non-hl-worker agent must NOT receive the hl-worker-specific `api` kwarg.
        _cfg_other, _cmd_other, ak_other = expand_and_build("worker_resp", agent_name="oracle")
        assert "api" not in ak_other

        # 3) Explicit api: chat -> /v1/chat/completions.
        cfg_chat, _cmd_chat, ak_chat = expand_and_build("worker_chat")
        assert ak_chat["api"] == "chat"
        worker_chat = HLWorkerHarborAgent(
            logs_dir=tmp_path / "logs_chat",
            model_name=str(cfg_chat["model"]),
            **ak_chat,
        )._build_agent(ToolRegistry())
        server.requests.clear()
        litellm.completion(
            **worker_chat.role_config.litellm_kwargs(),
            messages=[{"role": "user", "content": "hi"}],
        )
        assert len(server.requests) == 1
        assert server.requests[0]["path"] == "/v1/chat/completions"

        # 4) Omitted api -> no `api` kwarg emitted; dual-surface bare model auto-selects chat.
        cfg_auto, _cmd_auto, ak_auto = expand_and_build("worker_auto")
        assert "api" not in ak_auto
        worker_auto = HLWorkerHarborAgent(
            logs_dir=tmp_path / "logs_auto",
            model_name=str(cfg_auto["model"]),
            **ak_auto,
        )._build_agent(ToolRegistry())
        assert worker_auto.role_config.api is None
        server.requests.clear()
        litellm.completion(
            **worker_auto.role_config.litellm_kwargs(),
            messages=[{"role": "user", "content": "hi"}],
        )
        assert len(server.requests) == 1
        assert server.requests[0]["path"] == "/v1/chat/completions"

        # 5) Prefix-only compatibility control (no `api` field, openai/responses/gpt-5.5).
        cfg_pref, _cmd_pref, ak_pref = expand_and_build("worker_prefix")
        assert "api" not in ak_pref
        worker_pref = HLWorkerHarborAgent(
            logs_dir=tmp_path / "logs_pref",
            model_name=str(cfg_pref["model"]),
            **ak_pref,
        )._build_agent(ToolRegistry())
        server.requests.clear()
        litellm.completion(
            **worker_pref.role_config.litellm_kwargs(),
            messages=[{"role": "user", "content": "hi"}],
        )
        assert len(server.requests) == 1
        assert server.requests[0]["path"] == "/v1/responses"

        # 6) Responses-required-for-tools model pinned to `chat` fails BEFORE outbound transport.
        cfg_bad, _cmd_bad, ak_bad = expand_and_build("worker_astra_bad_chat")
        worker_bad = HLWorkerHarborAgent(
            logs_dir=tmp_path / "logs_bad",
            model_name=str(cfg_bad["model"]),
            **ak_bad,
        )._build_agent(ToolRegistry())
        server.requests.clear()
        with pytest.raises(ValueError, match="requires the Responses API"):
            worker_bad.role_config.litellm_kwargs(with_tools=True)
        assert server.requests == []
    finally:
        server.close()


# ---------------------------------------------------------------------------
# Issue #181: Successful output containing container error text must not abort
# ---------------------------------------------------------------------------


def test_issue_181_successful_container_error_text_does_not_terminate_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    log_file = tmp_path / "ops.log"
    log_file.write_text("example error: no such container\nservice \"main\" is not running\n", encoding="utf-8")

    # 1) Real Rust Worker: bash printing 'no such container' + read ops.log + done -> UNVERIFIED (not ERROR).
    responses = iter(
        [
            _tool_call_response([_tool_call("c1", "bash", {"command": "printf '%s' 'no such container'"})]),
            _tool_call_response([_tool_call("c2", "read", {"file_path": str(log_file)})]),
            _tool_call_response([_tool_call("c3", "done", {"summary": "checked logs"})]),
        ]
    )
    monkeypatch.setattr("litellm.completion", lambda **_: next(responses))
    agent = HLAgent()
    result = agent.run("Inspect logs and finish", {"task_id": "ops-task"})
    assert result.status == TrialStatus.UNVERIFIED
    assert any(tc["tool"] == "done" and tc["success"] for tc in result.tool_calls)
    assert all(
        tc["success"]
        for tc in result.tool_calls
        if tc["tool"] in {"bash", "read"} and tc.get("phase") != "bootstrap"
    )

    # 2) HarborShellTool with return_code=0 printing 'no such container' succeeds;
    #    with return_code=1 printing 'service "main" is not running' marks unavailable!
    async def _run_harbor_shell_check() -> None:
        loop = asyncio.get_running_loop()

        class FakeEnv:
            def __init__(self, rc: int, stdout: str, stderr: str = "") -> None:
                self.rc = rc
                self.stdout = stdout
                self.stderr = stderr

            async def exec(self, command: str, cwd=None, env=None, timeout_sec=None):
                return SimpleNamespace(return_code=self.rc, stdout=self.stdout, stderr=self.stderr)

        ok_tool = HarborShellTool(environment=FakeEnv(0, "no such container"), loop=loop)
        ok_res = await asyncio.to_thread(ok_tool.execute, "printf 'no such container'")
        assert ok_res.success is True
        assert not ok_res.metadata.get("terminal_environment_unavailable")

        dead_tool = HarborShellTool(
            environment=FakeEnv(1, "", 'service "main" is not running'),
            loop=loop,
        )
        dead_res = await asyncio.to_thread(dead_tool.execute, "ls")
        assert dead_res.success is False
        assert dead_res.metadata.get("terminal_environment_unavailable") is True

    asyncio.run(_run_harbor_shell_check())

    # 3) Real environment unavailable in Rust Worker still terminates with TrialStatus.ERROR.
    responses_dead = iter(
        [
            _tool_call_response([_tool_call("d1", "bash", {"command": "printf 'no such container' >&2; exit 1"})]),
            _tool_call_response([_tool_call("d2", "done", {})]),
        ]
    )
    monkeypatch.setattr("litellm.completion", lambda **_: next(responses_dead))
    agent_dead = HLAgent()
    dead_trial = agent_dead.run("Check dead container", {"task_id": "dead-task"})
    assert dead_trial.status == TrialStatus.ERROR
    assert not any(tc["tool"] == "done" for tc in dead_trial.tool_calls)


# ---------------------------------------------------------------------------
# Issue #182: Non-string todo content rejected; pending todos always block done
# ---------------------------------------------------------------------------


def test_issue_182_todo_schema_mismatch_rejected_and_pending_blocks_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1) Non-string content (123) fails with schema error, does not leave blocking item in Python store.
    calls = iter(
        [
            _tool_call_response(
                [_tool_call("t1", "todo_write", {"items": [{"content": 123, "status": "pending"}]})]
            ),
            _tool_call_response(
                [_tool_call("t2", "todo_write", {"items": [{"content": "real task", "status": "pending"}]})]
            ),
            _tool_call_response([_tool_call("t3", "done", {"summary": "premature"})]),
            _tool_call_response(
                [_tool_call("t4", "todo_write", {"items": [{"content": "real task", "status": "completed"}]})]
            ),
            _tool_call_response([_tool_call("t5", "done", {"summary": "really done"})]),
        ]
    )
    monkeypatch.setattr("litellm.completion", lambda **_: next(calls))
    agent = HLAgent()
    result = agent.run("Complete checklist", {"task_id": "todo-task"})

    todo_calls = [tc for tc in result.tool_calls if tc["tool"] == "todo_write"]
    assert todo_calls[0]["success"] is False
    assert "string" in todo_calls[0]["error"].lower()
    assert todo_calls[1]["success"] is True
    # First done attempt was blocked by pending todo, forcing turn 4/5.
    assert len(todo_calls) == 3
    assert result.status == TrialStatus.UNVERIFIED
    assert agent.todo_store.has_blocking_items() is False


# ---------------------------------------------------------------------------
# Issue #183: Reusing HLAgent isolates default todo store across tasks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preloaded", [False, True])
def test_issue_183_independent_todo_tools_share_pending_items(monkeypatch, preloaded):
    registry = ToolRegistry()
    reader, writer = TodoReadTool(), TodoWriteTool()
    for tool in (reader, writer, DoneTool()):
        registry.register(tool)
    pending = [{"content": "finish", "status": "pending"}]
    if preloaded:
        writer.store.replace(pending)
    calls = iter([
        *([] if preloaded else [_tool_call_response([_tool_call("w", "todo_write", {"items": pending})])]),
        _tool_call_response([_tool_call("r", "todo_read", {})]),
        _tool_call_response([_tool_call("d", "done", {"summary": "premature"})]),
        _tool_call_response([_tool_call("c", "todo_write", {"items": [{"content": "finish", "status": "completed"}]})]),
        _tool_call_response([_tool_call("f", "done", {"summary": "finished"})]),
    ])
    monkeypatch.setattr("litellm.completion", lambda **_: next(calls))
    agent = HLAgent(tool_registry=registry)
    result = agent.run("Complete checklist", {"task_id": "todo-test"})
    assert reader.store is writer.store is agent.todo_store
    assert "pending" in next(c["output"] for c in result.tool_calls if c["tool"] == "todo_read")
    assert writer.store.items[0].status == "completed"


def test_issue_183_reused_hlagent_isolates_todos_across_tasks_and_supports_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Task A writes pending todo then encounters fatal provider error / cancellation.
    task_a_calls = iter(
        [
            _tool_call_response(
                [_tool_call("a1", "todo_write", {"items": [{"content": "unfinished A", "status": "pending"}]})]
            ),
        ]
    )

    def task_a_llm(**kwargs):
        try:
            return next(task_a_calls)
        except StopIteration as exc:
            agent.cancel_current_run("simulated_abort")
            raise RuntimeError("simulated provider abort") from exc

    monkeypatch.setattr("litellm.completion", task_a_llm)
    agent = HLAgent()
    res_a = agent.run("Task A", {"task_id": "task-a"})
    assert res_a.status == TrialStatus.ERROR
    assert agent.todo_store.has_blocking_items() is True

    # Same-task recovery (task-a again) preserves pending todo and blocks premature done.
    recovery_calls = iter(
        [
            _tool_call_response([_tool_call("r1", "done", {})]),
            _tool_call_response(
                [_tool_call("r2", "todo_write", {"items": [{"content": "unfinished A", "status": "completed"}]})]
            ),
            _tool_call_response([_tool_call("r3", "done", {})]),
        ]
    )
    monkeypatch.setattr("litellm.completion", lambda **_: next(recovery_calls))
    res_a_rec = agent.run("Task A retry", {"task_id": "task-a"})
    assert res_a_rec.status == TrialStatus.UNVERIFIED
    assert any(tc["tool"] == "todo_write" for tc in res_a_rec.tool_calls)

    # Now leave another pending todo on task-a, then switch to task-b.
    task_a2_calls = iter(
        [
            _tool_call_response(
                [_tool_call("a2", "todo_write", {"items": [{"content": "stale A", "status": "pending"}]})]
            ),
        ]
    )

    def task_a2_llm(**kwargs):
        try:
            return next(task_a2_calls)
        except StopIteration as exc:
            agent.cancel_current_run("abort_2")
            raise RuntimeError("abort_2") from exc

    monkeypatch.setattr("litellm.completion", task_a2_llm)
    agent.run("Task A again", {"task_id": "task-a"})
    assert agent.todo_store.has_blocking_items() is True

    # Switching to task-b must isolate todo_store: immediate done succeeds in 1 LLM call!
    b_call_count = 0

    def task_b_llm(**kwargs):
        nonlocal b_call_count
        b_call_count += 1
        return _tool_call_response([_tool_call("b1", "done", {"summary": "done B"})])

    monkeypatch.setattr("litellm.completion", task_b_llm)
    res_b = agent.run("Task B", {"task_id": "task-b"})
    assert res_b.status == TrialStatus.UNVERIFIED
    assert b_call_count == 1
    assert agent.todo_store.has_blocking_items() is False

    # Caller-prepopulated todo_store is preserved and shared with todo tools.
    pre_store = TodoStore()
    pre_store.replace([{"id": "p1", "content": "prepopulated", "status": "pending"}])
    agent.todo_store = pre_store
    pre_calls = iter(
        [
            _tool_call_response([_tool_call("p1", "done", {})]),
            _tool_call_response(
                [_tool_call("p2", "todo_write", {"items": [{"id": "p1", "content": "prepopulated", "status": "completed"}]})]
            ),
            _tool_call_response([_tool_call("p3", "done", {})]),
        ]
    )
    monkeypatch.setattr("litellm.completion", lambda **_: next(pre_calls))
    res_c = agent.run("Task C", {"task_id": "task-c"})
    assert res_c.status == TrialStatus.UNVERIFIED
    assert pre_store.has_blocking_items() is False


# ---------------------------------------------------------------------------
# Issue #184: Valid non-object JSON tool arguments must go to correction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_args", ["[]", "null", "123", '"hello"', "true"])
def test_issue_184_non_object_json_args_rejected_without_executing_tool(
    monkeypatch: pytest.MonkeyPatch,
    bad_args: str,
) -> None:
    # First call uses non-object JSON for `done` and `todo_read`; second uses valid `{}`.
    calls = iter(
        [
            _tool_call_response(
                [
                    _tool_call("bad-read", "todo_read", bad_args),
                    _tool_call("bad-done", "done", bad_args),
                ]
            ),
            _tool_call_response([_tool_call("ok-read", "todo_read", "{}")]),
            _tool_call_response([_tool_call("ok-done", "done", "{}")]),
        ]
    )
    monkeypatch.setattr("litellm.completion", lambda **_: next(calls))
    agent = HLAgent()
    result = agent.run("Finish task", {"task_id": "args-task"})

    assert result.status == TrialStatus.UNVERIFIED
    non_bootstrap = [tc for tc in result.tool_calls if tc.get("phase") != "bootstrap"]
    assert non_bootstrap[0]["tool"] == "todo_read"
    assert non_bootstrap[0]["success"] is False
    assert "expected a JSON object" in non_bootstrap[0]["error"]
    assert non_bootstrap[1]["tool"] == "done"
    assert non_bootstrap[1]["success"] is False
    assert "expected a JSON object" in non_bootstrap[1]["error"]
    assert non_bootstrap[2]["tool"] == "todo_read" and non_bootstrap[2]["success"] is True
    assert non_bootstrap[3]["tool"] == "done" and non_bootstrap[3]["success"] is True


# ---------------------------------------------------------------------------
# Issue #194: Sanitized same-task analysis lessons reach Worker context
# ---------------------------------------------------------------------------


def test_issue_194_same_task_analysis_lesson_reaches_worker_without_leaks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    memory = FileSystemMemory(base_path=str(tmp_path / "trials"))
    analysis_dir = memory.analysis_dir / "camp-1" / "summary_001"
    analysis_dir.mkdir(parents=True)
    synthetic_marker = "SYNTHETIC_ANALYSIS_LESSON_MARKER_194"
    (analysis_dir / "summary.json").write_text(
        json.dumps(
            {
                "summary_id": "summary_001",
                "weakness_signatures": [
                    {
                        "task_ids": ["task-target"],
                        "failure_category": "missing_verification",
                        "verifier_failure": "SECRET_VERIFIER_ASSERTION in /tests/test_outputs.py failed",
                        "agent_contribution": "Edited /root/private/host_file.py and skipped local check",
                        "reusable_mechanism": f"{synthetic_marker}: verify output artifact before done",
                    },
                    {
                        "task_ids": ["other-task"],
                        "failure_category": "other_issue",
                        "reusable_mechanism": "OTHER_TASK_ONLY_MARKER",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    harbor_mock = Mock()
    captured_agent_configs: list[dict[str, object]] = []

    def fake_run_task(*, task_id, agent_config, timeout_audit, jobs_dir):
        captured_agent_configs.append(dict(agent_config))
        return TrialResult(
            trial_id="t1",
            task_id=task_id,
            task_domain=TaskDomain.SOFTWARE_ENGINEERING,
            task_difficulty=TaskDifficulty.EASY,
            status=TrialStatus.PASSED,
            score=1.0,
            verified=True,
        )

    harbor_mock.run_task.side_effect = fake_run_task
    loop_runner = HarborLoopRunner(
        harbor=harbor_mock,
        agent_config={"agent": "hl-worker", "model": "gpt-5.4", "provider": "openai"},
        timeout_audit=None,
        jobs_dir=str(tmp_path / "jobs"),
    )
    loop = HLLoop(memory=memory)
    loop.run_iteration(
        tasks=["task-target"],
        task_instructions={"task-target": "solve task"},
        task_contexts={"task-target": {"task_id": "task-target"}},
        agent_runner=loop_runner,
    )

    assert len(captured_agent_configs) == 1
    cmd = HarborRunner().build_command(
        "task-target",
        captured_agent_configs[0],
        jobs_dir=tmp_path / "jobs",
    )
    ak = _parse_agent_kwargs_from_argv(cmd.argv)
    assert "previous_errors" in ak

    # Pass through real HLWorkerHarborAgent -> HLAgent -> Rust Worker prompt capture!
    captured_messages: list[list[dict[str, object]]] = []

    def fake_llm(**kwargs):
        captured_messages.append(list(kwargs.get("messages") or []))
        return _tool_call_response([_tool_call("d1", "done", {"summary": "done"})])

    monkeypatch.setattr("litellm.completion", fake_llm)
    adapter = HLWorkerHarborAgent(
        logs_dir=tmp_path / "agent_logs",
        model_name="gpt-5.4",
        **ak,
    )
    monkeypatch.setattr(adapter, "_build_environment_registry", lambda env, loop: ToolRegistry())
    context = SimpleNamespace()
    asyncio.run(
        adapter.run(
            "Solve task-target",
            SimpleNamespace(environment_name="task-target"),
            context,
        )
    )

    assert captured_messages
    prompt_blob = json.dumps(captured_messages[0])
    assert synthetic_marker in prompt_blob
    assert "SECRET_VERIFIER_ASSERTION" not in prompt_blob
    assert "/tests/test_outputs.py" not in prompt_blob
    assert "OTHER_TASK_ONLY_MARKER" not in prompt_blob
    assert "/root/private/host_file.py" not in prompt_blob


# ---------------------------------------------------------------------------
# Issue #201: Word boundary in static secret hygiene audit
# ---------------------------------------------------------------------------


def test_issue_201_secret_hygiene_ignores_task_misunderstanding_but_flags_real_key(
    tmp_path: Path,
) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "report.md").write_text(
        "| `pkt_02` | `mission-attributed-task-misunderstanding` |\n",
        encoding="utf-8",
    )
    clean_item = _check_secret_hygiene(tmp_path)
    assert clean_item.status == "pass"

    # Real-shaped key still flagged.
    (docs_dir / "leak.md").write_text(
        "OPENAI_API_KEY=" + "sk-" + "aB3dEf9hKmNpQrStUvWx\n",
        encoding="utf-8",
    )
    leak_item = _check_secret_hygiene(tmp_path)
    assert leak_item.status == "missing"
    assert any("docs/leak.md:1" in note for note in leak_item.notes)


# ---------------------------------------------------------------------------
# Issue #202: Consistent terminal ** semantics across Python 3.12, 3.14 & Bash
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    os.name != "posix" or shutil.which("bash") is None or shutil.which("find") is None,
    reason="POSIX Bash/find required",
)
@pytest.mark.parametrize("pattern", ["**", "**/", "src/**", "src/**/", "empty/**", "empty/**/"])
def test_issue_202_terminal_double_star_matches_across_python_versions_and_bash(
    tmp_path: Path,
    pattern: str,
) -> None:
    for rel in [
        "a.py",
        ".root.py",
        "src/a.py",
        "src/.hidden.py",
        "src/deep/b.py",
        ".dot/visible.py",
    ]:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(rel, encoding="utf-8")
    (tmp_path / "empty").mkdir()

    py_current = subprocess.run(
        [sys.executable, "-c", _HARBOR_GLOB_PYTHON],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "HL_ROOT": str(tmp_path.resolve()), "HL_PATTERN": pattern},
    )
    bash_fb = subprocess.run(
        ["bash", "-c", _GLOB_FALLBACK_SCRIPT],
        capture_output=True,
        text=True,
        check=True,
        env={
            **os.environ,
            "HL_ROOT": str(tmp_path.resolve()),
            "HL_PATTERN": pattern,
            "HL_RECURSIVE": "1",
        },
    )
    assert bash_fb.stdout.splitlines() == py_current.stdout.splitlines()

    if pattern in {"**", "src/**"}:
        # Terminal ** without slash includes both files and directories.
        assert any(line.endswith("src/a.py") for line in py_current.stdout.splitlines())
        assert any(line.endswith("src/.hidden.py") for line in py_current.stdout.splitlines())
    elif pattern in {"**/", "src/**/"}:
        # Explicit trailing slash matches directories only.
        assert all(Path(line).is_dir() for line in py_current.stdout.splitlines())

    py314 = Path("/root/.local/bin/python3.14")
    if py314.is_file():
        res_314 = subprocess.run(
            [str(py314), "-c", _HARBOR_GLOB_PYTHON],
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "HL_ROOT": str(tmp_path.resolve()), "HL_PATTERN": pattern},
        )
        assert res_314.stdout.splitlines() == py_current.stdout.splitlines()
        assert res_314.stdout.splitlines() == bash_fb.stdout.splitlines()


# ---------------------------------------------------------------------------
# Issue #203: Replay receipts with Unicode line/paragraph separators U+2028/U+2029
# ---------------------------------------------------------------------------


def test_issue_203_replay_receipts_survive_unicode_line_separators(tmp_path: Path) -> None:
    result_file = tmp_path / "result.json"
    traj_file = tmp_path / "trajectory.jsonl"
    result_bytes = json.dumps({"trial_id": "a", "status": "failed", "score": 0.0}).encode("utf-8")
    traj_bytes = (
        json.dumps({"type": "assistant_message", "content": "line1\u2028line2\u2029line3"}, ensure_ascii=False)
        + "\n"
    ).encode("utf-8")
    result_file.write_bytes(result_bytes)
    traj_file.write_bytes(traj_bytes)

    r1 = replay_archived_trial_directory(
        tmp_path,
        analyzer=lambda _: {"text": "first\u2028second\u2029third\nfourth"},
        analyzer_version="v1",
    )
    r2 = replay_archived_trial_directory(
        tmp_path,
        analyzer=lambda _: {"text": "again\u2028ok"},
        analyzer_version="v2",
    )

    loaded = load_archived_evaluation_receipts(tmp_path)
    assert len(loaded) == 2
    assert loaded[0]["diagnostics"]["text"] == "first\u2028second\u2029third\nfourth"
    assert loaded[1]["diagnostics"]["text"] == "again\u2028ok"
    assert r1.source_verdict_sha256 == r2.source_verdict_sha256
    assert r1.source_verdict_sha256 == compute_archived_verdict_sha256(
        {
            "trial_id": "a",
            "status": "failed",
            "score": 0.0,
            "trajectory": [{"type": "assistant_message", "content": "line1\u2028line2\u2029line3"}],
        }
    )
    assert result_file.read_bytes() == result_bytes
    assert traj_file.read_bytes() == traj_bytes
