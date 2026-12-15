"""HLAgent Python boundary for the Rust TerminalBench Worker core.

The task-solving loop is implemented in ``crates/hl-worker-core``. This module
keeps the Harbor/LiteLLM/Python-tool compatibility surface: it launches the
Rust JSONL worker, executes requested Python tools, adapts model responses, and
converts the final Rust payload into the existing ``TrialResult`` contract.
Prompt assembly and other dynamically updated Worker policy decisions live in
the Rust core.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event, Lock, RLock
from typing import Any, Callable

import litellm
from bench.usage import (
    USAGE_SCHEMA,
    extract_raw_usage_counts,
    normalize_worker_usage,
    summarize_usage_observations,
)
from bench.worker_metrics import valid_turn_count, worker_metrics_metadata

from harness.config import HarnessConfig, RoleModelConfig
from harness.tools.registry import ToolRegistry
from harness.tools.shell import ShellTool
from harness.tools.file_read import FileReadTool
from harness.tools.file_edit import FileEditTool
from harness.tools.file_write import FileWriteTool
from harness.tools.search import GrepTool, GlobTool
from harness.tools.goal import GoalReadTool
from harness.tools.todo import TodoReadTool, TodoStore, TodoWriteTool
from harness.tools.verify import VerifyTool
from harness.tools.done import DoneTool
from harness.tools.base import ToolResult

from hl.types import TrialResult, TrialStatus

# One-step reasoning-effort ladder used by the core's one-shot output-cap
# escalation. Levels without a lower neighbor are absent on purpose: the
# request is then left untouched instead of guessing a provider value.
_OUTPUT_CAP_EFFORT_STEP_DOWN: dict[str, str] = {
    "max": "high",
    "xhigh": "high",
    "high": "medium",
    "medium": "low",
    "low": "minimal",
}


@dataclass
class HLAgent:
    """Harbor-facing Worker adapter backed by the Rust harness agent core."""

    config: HarnessConfig = field(default_factory=HarnessConfig.create_default)
    tool_registry: ToolRegistry = field(default_factory=ToolRegistry)
    role_config: RoleModelConfig | None = None

    # Runtime state mirrored from Rust for existing Harbor/trial contracts.
    # ``0`` means no turn-count reference; the Rust core never stops solely
    # because a turn counter reached this value.
    max_turns_audit: int = 0
    messages: list[dict[str, Any]] = field(default_factory=list)
    turn_count: int = 0
    _model_requests_observed: bool = field(default=False, init=False, repr=False)
    tool_call_history: list[dict[str, Any]] = field(default_factory=list)
    trajectory: list[dict[str, Any]] = field(default_factory=list)
    token_usage: dict[str, int] = field(default_factory=dict)
    _live_usage_observations: list[dict[str, Any]] = field(
        default_factory=list,
        init=False,
        repr=False,
    )
    todo_store: TodoStore = field(default_factory=TodoStore)
    _last_task_id: str | None = field(default=None, init=False, repr=False)
    _last_todo_store_id: int | None = field(default=None, init=False, repr=False)
    _last_todo_snapshot: tuple[tuple[str, str, str], ...] | None = field(
        default=None,
        init=False,
        repr=False,
    )
    trajectory_event_sink: Callable[[dict[str, Any]], None] | None = None
    completion_blockers: list[str] = field(default_factory=list)
    _active_process: subprocess.Popen[str] | None = field(
        default=None,
        init=False,
        repr=False,
    )
    _process_lock: Lock = field(default_factory=Lock, init=False, repr=False)
    _live_state_lock: RLock = field(default_factory=RLock, init=False, repr=False)
    _run_cancellation: Event | None = field(default=None, init=False, repr=False)

    # Policy knobs forwarded to the Rust core. They remain configurable from
    # Python/Harbor while Rust owns the Worker loop decisions.
    compaction_char_threshold: int = 120000
    verification_checkpoint_turns: tuple[int, ...] = (8, 16, 24, 32)
    verification_checkpoint_cooldown_turns: int = 4
    verification_checkpoint_max: int = 4
    verification_checkpoint_min_tool_calls: int = 4
    no_progress_checkpoint_tool_calls: int = 12
    no_progress_checkpoint_cooldown_turns: int = 8
    no_progress_checkpoint_max: int = 2
    # Compatibility/audit-only field kept for older configs. The Rust Worker
    # no-progress pivot is evidence-driven and does not use max_turns percent
    # thresholds as a stop or near-stop signal.
    late_no_progress_turn_percent: int = 70
    stalled_tool_loop_calls: int = 20
    stalled_tool_loop_cooldown_turns: int = 8
    stalled_tool_loop_max: int = 2
    deliverable_checkpoint_min_tool_calls: int = 8
    deliverable_checkpoint_cooldown_turns: int = 8
    deliverable_checkpoint_max: int = 2
    empty_response_recovery_limit: int = 3
    ephemeral_tool_output_max_chars: int = 4000
    ephemeral_tool_output_keep_recent: int = 4

    def __post_init__(self):
        if len(self.tool_registry) == 0:
            self._register_default_tools()
        self._bound_todo_store_id: int | None = id(self.todo_store)

    @property
    def max_turns(self) -> int:
        """Backward-compatible alias for the audit-only turn reference."""
        return self.max_turns_audit

    @max_turns.setter
    def max_turns(self, value: int) -> None:
        self.max_turns_audit = value

    def _register_default_tools(self) -> None:
        """Register the core Python tool adapters exposed to the Rust worker."""
        for tool in [
            ShellTool(),
            FileReadTool(),
            FileEditTool(),
            FileWriteTool(),
            GrepTool(),
            GlobTool(),
            TodoReadTool(store=self.todo_store),
            TodoWriteTool(store=self.todo_store),
            GoalReadTool(),
            VerifyTool(),
            DoneTool(),
        ]:
            self.tool_registry.register(tool)

    def _configure_goal_tool(self, task_context: dict[str, Any]) -> None:
        tool = self.tool_registry.get("goal_read")
        if tool is None or not hasattr(tool, "goal_path"):
            return
        tool.goal_path = self._goal_path_from_context(task_context)

    def _goal_path_from_context(self, task_context: dict[str, Any]) -> Path | None:
        raw = task_context.get("goal_path") or task_context.get("hl_goal_path")
        if isinstance(raw, str) and raw.strip():
            return Path(raw)
        if isinstance(raw, Path):
            return raw
        if raw is not None:
            try:
                return Path(raw)
            except TypeError:
                return None
        return None

    def run(self, task_instruction: str, task_context: dict[str, Any]) -> TrialResult:
        """Execute a TerminalBench task through the Rust Worker core."""

        with self._process_lock:
            if self._run_cancellation is None:
                self._run_cancellation = Event()
            cancellation = self._run_cancellation
        self._initialize_run_state(task_instruction, task_context)
        try:
            self._raise_if_cancelled()
            return self._run_rust_core(task_instruction, task_context)
        except Exception as exc:
            self._append_trajectory(
                {
                    "type": "rust_worker_core_error",
                    "error": str(exc),
                }
            )
            with self._live_state_lock:
                live_usage, live_obs = self.snapshot_live_usage_state()
                turn_count = self.turn_count
                tool_calls = list(self.tool_call_history)
                trajectory = list(self.trajectory)
            error_metadata: dict[str, Any] = {
                "rust_worker_core_error": True,
                **worker_metrics_metadata(turn_count, "partial"),
            }
            if live_obs is not None:
                error_metadata["token_usage_observation"] = live_obs
            return TrialResult(
                trial_id=task_context.get("task_id", "unknown"),
                task_id=task_context.get("task_id", "unknown"),
                task_domain=self._task_domain(task_context.get("domain")),
                task_difficulty=self._task_difficulty(task_context.get("difficulty")),
                status=TrialStatus.ERROR,
                score=0.0,
                verified=False,
                verifier_output=(
                    "Rust Worker core failed before reliable Harbor verification."
                ),
                tool_calls=tool_calls,
                turn_count=turn_count,
                trajectory=trajectory,
                model_used=self._model_name(),
                token_usage=live_usage,
                error_log=[f"Rust Worker core failed: {exc}"],
                metadata=error_metadata,
            )
        finally:
            self._last_task_id = str(task_context.get("task_id") or "unknown")
            self._last_todo_store_id = id(self.todo_store)
            self._last_todo_snapshot = tuple(
                (item.id, item.content, item.status) for item in self.todo_store.items
            )
            with self._process_lock:
                if self._run_cancellation is cancellation:
                    self._run_cancellation = None

    def _prepare_run_cancellation(self) -> None:
        """Arm Harbor cancellation before its executor thread can start."""
        with self._process_lock:
            self._run_cancellation = Event()

    def _raise_if_cancelled(self) -> None:
        with self._process_lock:
            cancelled = self._run_cancellation is not None and self._run_cancellation.is_set()
        if cancelled:
            raise RuntimeError("Rust Worker run was cancelled")

    def cancel_current_run(self, reason: str = "cancelled") -> None:
        """Terminate the active Rust Worker process after Harbor cancels a trial."""

        with self._process_lock:
            if self._run_cancellation is not None:
                self._run_cancellation.set()
            process = self._active_process
        if process is None:
            return
        self._append_trajectory(
            {
                "type": "rust_worker_core_cancelled",
                "reason": reason,
                "loop_stop_condition": False,
                "timeout_seconds_stop_condition": False,
            }
        )
        self._terminate_process(process)

    def _initialize_run_state(
        self,
        task_instruction: str,
        task_context: dict[str, Any],
    ) -> None:
        with self._live_state_lock:
            self.turn_count = 0
            self._model_requests_observed = True
            self.messages = []
            self.tool_call_history = []
            self.trajectory = []
            self.token_usage = {}
            self._live_usage_observations = []
            self.completion_blockers = []
        self._prepare_task_todo_store(task_context)
        self._configure_goal_tool(task_context)

    def _prepare_task_todo_store(self, task_context: dict[str, Any]) -> None:
        current_task_id = str(task_context.get("task_id") or "unknown")
        previous_store = self.todo_store
        current_snapshot = tuple(
            (item.id, item.content, item.status) for item in self.todo_store.items
        )
        todo_replaced_before_first_run = (
            self._last_todo_store_id is None
            and getattr(self, "_bound_todo_store_id", None) is not None
            and id(self.todo_store) != self._bound_todo_store_id
        )
        caller_prepopulated = todo_replaced_before_first_run or (
            self._last_todo_store_id is not None
            and (
                id(self.todo_store) != self._last_todo_store_id
                or current_snapshot != self._last_todo_snapshot
            )
        )
        switching_tasks = (
            self._last_task_id is not None
            and not caller_prepopulated
            and (current_task_id != self._last_task_id or current_task_id == "unknown")
        )
        if switching_tasks:
            self.todo_store = TodoStore()

        # If the caller pre-populated self.todo_store directly (e.g. passing
        # todo_store=prepopulated with a custom tool_registry, or mutating
        # agent.todo_store before run 1), keep self.todo_store and sync tools.
        # Otherwise, if the caller registered custom todo_read/todo_write tools
        # bound to a custom TodoStore, adopt that store instead of overwriting.
        initial_direct_prepopulated = (
            self._last_task_id is None and bool(self.todo_store.items)
        )
        if not switching_tasks and not caller_prepopulated and not initial_direct_prepopulated:
            for tool_name in ("todo_read", "todo_write"):
                tool = self.tool_registry.get(tool_name)
                tool_store = getattr(tool, "store", None) if tool is not None else None
                if tool_store is not None and tool_store is not self.todo_store:
                    self.todo_store = tool_store
                    break

        for tool_name in ("todo_read", "todo_write"):
            tool = self.tool_registry.get(tool_name)
            if tool is None or not hasattr(tool, "store"):
                continue
            if (
                switching_tasks
                or caller_prepopulated
                or initial_direct_prepopulated
                or getattr(tool, "store", None) is previous_store
            ):
                tool.store = self.todo_store
        self._bound_todo_store_id = id(self.todo_store)

    def _run_rust_core(
        self,
        task_instruction: str,
        task_context: dict[str, Any],
    ) -> TrialResult:
        command = self._rust_worker_command()
        self._raise_if_cancelled()
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        assert process.stdin is not None
        assert process.stdout is not None
        with self._process_lock:
            self._active_process = process

        try:
            self._raise_if_cancelled()
            self._write_bridge_event(
                process,
                {
                    "type": "start",
                    "request": self._rust_worker_request(task_instruction, task_context),
                },
            )

            final_payload: dict[str, Any] | None = None
            for line in process.stdout:
                if not line.strip():
                    continue
                event = json.loads(line)
                self._raise_if_cancelled()
                event_type = event.get("type")
                if event_type == "llm_request":
                    self.turn_count += 1
                    self.messages = list(event.get("messages") or [])
                    try:
                        response = litellm.completion(
                            **self._apply_request_hints(
                                self._completion_kwargs_for_bridge(
                                    self.messages,
                                    list(event.get("tool_schemas") or []),
                                ),
                                event.get("request_hints"),
                            )
                        )
                    except Exception as exc:
                        self._write_bridge_event(
                            process,
                            {
                                "type": "llm_response",
                                "payload": self._llm_error_response_payload(exc),
                            },
                        )
                        continue
                    try:
                        payload = self._llm_response_payload(response)
                    except Exception as exc:
                        self._write_bridge_event(
                            process,
                            {
                                "type": "llm_response",
                                "payload": self._llm_error_response_payload(exc),
                            },
                        )
                        continue
                    self._write_bridge_event(
                        process,
                        {
                            "type": "llm_response",
                            "payload": payload,
                        },
                    )
                elif event_type == "tool_request":
                    self._write_bridge_event(
                        process,
                        {
                            "type": "tool_response",
                            "payload": self._execute_bridge_tool(event),
                        },
                    )
                elif event_type == "trajectory_event":
                    trajectory_event = event.get("event")
                    if isinstance(trajectory_event, dict):
                        self._append_trajectory(trajectory_event)
                elif event_type == "final":
                    final_payload = dict(event.get("result") or {})
                    break
                elif event_type == "fatal":
                    raise RuntimeError(str(event.get("error") or "Rust Worker core fatal error"))
                else:
                    raise RuntimeError(f"Unknown Rust Worker core event: {event_type!r}")

            stderr = process.stderr.read() if process.stderr is not None else ""
            return_code = process.wait()
            if final_payload is None:
                raise RuntimeError(
                    "Rust Worker core exited without a final result"
                    + (f": {stderr.strip()}" if stderr.strip() else "")
                )
            if return_code != 0:
                raise RuntimeError(
                    f"Rust Worker core exited with code {return_code}"
                    + (f": {stderr.strip()}" if stderr.strip() else "")
                )
            return self._trial_result_from_rust(final_payload, task_context)
        finally:
            if process.poll() is None:
                self._terminate_process(process)
            with self._process_lock:
                if self._active_process is process:
                    self._active_process = None

    def _terminate_process(self, process: subprocess.Popen[str]) -> None:
        if process.poll() is not None:
            return
        self._send_process_signal(process, signal.SIGTERM)
        if process.poll() is None:
            killed = self._send_process_signal(process, signal.SIGKILL)
            if killed:
                process.wait()
        for stream in (process.stdin, process.stdout, process.stderr):
            try:
                if stream is not None:
                    stream.close()
            except Exception:
                pass
        if process.poll() is not None:
            process.wait()

    def _send_process_signal(
        self,
        process: subprocess.Popen[str],
        sig: signal.Signals,
    ) -> bool:
        try:
            os.killpg(process.pid, sig)
            return True
        except (ProcessLookupError, PermissionError):
            return False
        except Exception:
            try:
                process.send_signal(sig)
                return True
            except Exception:
                return False

    def _rust_worker_command(self) -> list[str]:
        explicit = os.environ.get("HL_WORKER_RUST_BIN")
        if explicit:
            return [explicit]
        repo_root = Path(__file__).resolve().parents[1]
        crate_root = repo_root / "crates" / "hl-worker-core"
        # Prefer an already-built binary. Launching via ``cargo run`` forces a
        # crates.io index refresh on every trial, which fails on offline or
        # read-only registry mounts; the prebuilt binary avoids that and is
        # faster. Skip stale binaries so local source edits and tests do not
        # silently run an older Worker core.
        for profile in ("release", "debug"):
            candidate = crate_root / "target" / profile / "hl-worker-core"
            if (
                candidate.is_file()
                and os.access(candidate, os.X_OK)
                and self._rust_worker_binary_is_current(candidate, crate_root)
            ):
                return [str(candidate)]
        manifest = crate_root / "Cargo.toml"
        return [
            "cargo",
            "+stable",
            "run",
            "--quiet",
            "--manifest-path",
            str(manifest),
            "--",
        ]

    def _rust_worker_binary_is_current(self, candidate: Path, crate_root: Path) -> bool:
        try:
            binary_mtime = candidate.stat().st_mtime
            source_mtime = max(
                path.stat().st_mtime
                for path in (crate_root / "src").rglob("*.rs")
                if path.is_file()
            )
        except (OSError, ValueError):
            return True
        return binary_mtime >= source_mtime

    def _rust_worker_request(
        self,
        task_instruction: str,
        task_context: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "task_instruction": task_instruction,
            "task_context": self._jsonable(task_context),
            "initial_messages": self.messages,
            "initial_trajectory": self.trajectory,
            "tool_schemas": self.tool_registry.get_schemas(),
            "max_turns_audit": self.max_turns_audit,
            "model_used": self._model_name(),
            "todo_items": self._todo_items_payload(),
            "verification_command": "",
            "prompt_policy": self._prompt_policy_payload(task_context),
            "thresholds": {
                "compaction_char_threshold": self.compaction_char_threshold,
                "verification_checkpoint_turns": list(self.verification_checkpoint_turns),
                "verification_checkpoint_cooldown_turns": self.verification_checkpoint_cooldown_turns,
                "verification_checkpoint_max": self.verification_checkpoint_max,
                "verification_checkpoint_min_tool_calls": self.verification_checkpoint_min_tool_calls,
                "no_progress_checkpoint_tool_calls": self.no_progress_checkpoint_tool_calls,
                "no_progress_checkpoint_cooldown_turns": self.no_progress_checkpoint_cooldown_turns,
                "no_progress_checkpoint_max": self.no_progress_checkpoint_max,
                "late_no_progress_turn_percent": self.late_no_progress_turn_percent,
                "stalled_tool_loop_calls": self.stalled_tool_loop_calls,
                "stalled_tool_loop_cooldown_turns": self.stalled_tool_loop_cooldown_turns,
                "stalled_tool_loop_max": self.stalled_tool_loop_max,
                "deliverable_checkpoint_min_tool_calls": self.deliverable_checkpoint_min_tool_calls,
                "deliverable_checkpoint_cooldown_turns": self.deliverable_checkpoint_cooldown_turns,
                "deliverable_checkpoint_max": self.deliverable_checkpoint_max,
                "empty_response_recovery_limit": self.empty_response_recovery_limit,
                "ephemeral_tool_output_max_chars": self.ephemeral_tool_output_max_chars,
                "ephemeral_tool_output_keep_recent": self.ephemeral_tool_output_keep_recent,
            },
        }

    def _completion_kwargs_for_bridge(
        self,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
    ) -> dict[str, Any]:
        self.messages = messages
        has_tools = bool(tool_schemas)
        if self.role_config is not None:
            kwargs = self.role_config.litellm_kwargs(with_tools=has_tools)
        else:
            kwargs = {"model": self.config.model}
        kwargs.update(
            {
                "messages": self._provider_messages(),
                "tools": tool_schemas,
                "tool_choice": "auto",
            }
        )
        return kwargs

    def _apply_request_hints(
        self,
        kwargs: dict[str, Any],
        request_hints: Any,
    ) -> dict[str, Any]:
        """Apply one-shot per-request hints emitted by the Rust Worker core.

        The core arms ``reasoning_effort_step_down`` after repeated turns that
        were cut off at the per-turn output limit while still reasoning. The
        step-down keeps the next turn inside the same output cap and the same
        per-request timeout; retries are disabled for that single request so an
        unexpected provider rejection cannot be retried. When no lower effort
        level is configured the request is left untouched.
        """

        if not isinstance(request_hints, dict):
            return kwargs
        if request_hints.get("reasoning_effort_step_down") is not True:
            return kwargs
        effort = kwargs.get("reasoning_effort")
        current = effort.get("effort") if isinstance(effort, dict) else effort
        if not isinstance(current, str):
            return kwargs
        lowered = _OUTPUT_CAP_EFFORT_STEP_DOWN.get(current.strip().lower())
        if lowered is None:
            return kwargs
        updated = dict(kwargs)
        updated["reasoning_effort"] = (
            {"effort": lowered} if isinstance(effort, dict) else lowered
        )
        if request_hints.get("disable_retries") is True:
            updated["num_retries"] = 0
        return updated

    @staticmethod
    def _choice_finish_reason(choice: Any) -> str | None:
        finish_reason = getattr(choice, "finish_reason", None)
        if finish_reason is None and isinstance(choice, dict):
            finish_reason = choice.get("finish_reason")
        if finish_reason is None:
            return None
        text = str(finish_reason).strip()
        return text or None

    def _llm_response_payload(self, response: Any) -> dict[str, Any]:
        choice = response.choices[0]
        message = choice.message
        tool_calls = []
        for tool_call in getattr(message, "tool_calls", None) or []:
            tool_calls.append(
                {
                    "id": tool_call.id,
                    "name": tool_call.function.name,
                    "arguments": tool_call.function.arguments,
                }
            )
        usage = getattr(response, "usage", None)
        if usage is None and isinstance(response, dict):
            usage = response.get("usage")
        counts, observation = normalize_worker_usage(usage)
        usage_details = extract_raw_usage_counts(usage, counts, observation)
        return {
            "message": {
                "content": getattr(message, "content", None) or "",
                "reasoning_content": self._message_reasoning_content(message),
                "tool_calls": tool_calls,
            },
            "finish_reason": self._choice_finish_reason(choice),
            "usage": counts,
            "usage_observation": observation,
            "usage_details": usage_details,
        }

    def _llm_error_response_payload(self, exc: Exception) -> dict[str, Any]:
        context_overflow = isinstance(exc, litellm.ContextWindowExceededError) or getattr(
            exc, "code", None
        ) in ("context_length_exceeded", "context_window_exceeded")
        transient = isinstance(exc, (TimeoutError, ConnectionError, litellm.Timeout,
                                     litellm.RateLimitError, litellm.APIConnectionError))
        return {
            "message": {
                "content": "",
                "reasoning_content": None,
                "tool_calls": [],
            },
            "usage": {},
            "error": {
                "type": exc.__class__.__name__,
                "message": _truncate(str(exc) or repr(exc), 1000),
                "kind": "context_overflow" if context_overflow else "transient" if transient else "provider_error",
            },
        }

    def _usage_payload(self, response: Any) -> dict[str, int]:
        usage = getattr(response, "usage", None)
        if usage is None and isinstance(response, dict):
            usage = response.get("usage")
        return normalize_worker_usage(usage)[0]

    def _execute_bridge_tool(self, event: dict[str, Any]) -> dict[str, Any]:
        tool_name = str(event.get("tool") or "")
        args = event.get("args")
        if not isinstance(args, dict):
            args = {}
        blocked = self._blocked_verifier_artifact_search(tool_name, args)
        if blocked is not None:
            return {
                "success": blocked.success,
                "output": blocked.output,
                "error": blocked.error,
                "duration_ms": blocked.duration_ms,
                "metadata": blocked.metadata,
            }
        result = self.tool_registry.execute(tool_name, **args)
        return {
            "success": result.success,
            "output": result.output,
            "error": result.error,
            "duration_ms": result.duration_ms,
            "metadata": result.metadata,
        }

    def _blocked_verifier_artifact_search(
        self, tool_name: str, args: dict[str, Any]
    ) -> ToolResult | None:
        observed = _tool_argument_search_text(tool_name, args)
        if observed is None or not _looks_like_verifier_artifact_search(observed):
            return None
        return ToolResult(
            success=False,
            output="",
            error=(
                "Blocked hidden verifier artifact search: "
                f"{_truncate(observed.strip(), 500)}. "
                "Harbor/verifier runtime logs and dependency caches are not "
                "TerminalBench task workspace evidence. Do not inspect "
                "/logs/verifier, /tmp/hl-verifier-cache, hidden verifier "
                "artifacts, or Harbor internals; use the current workspace, "
                "visible task files/tests, task-provided checks, and bounded "
                "same-task memory summaries instead."
            ),
            metadata={
                "semantic_failure_kind": "blocked_verifier_artifact_search",
                "blocked_reason": "verifier_artifact_search",
            },
        )

    def _write_bridge_event(
        self,
        process: subprocess.Popen[str],
        payload: dict[str, Any],
    ) -> None:
        if process.stdin is None:
            raise RuntimeError("Rust Worker core stdin is closed")
        process.stdin.write(json.dumps(payload) + "\n")
        process.stdin.flush()

    def _trial_result_from_rust(
        self,
        payload: dict[str, Any],
        task_context: dict[str, Any],
    ) -> TrialResult:
        with self._live_state_lock:
            self.messages = list(payload.get("messages") or self.messages)
            turn_count = (valid_turn_count(payload["turn_count"]) if "turn_count" in payload
                          else self.turn_count if self._model_requests_observed else None)
            if turn_count is not None:
                self.turn_count = turn_count
            if "tool_calls" in payload:
                self.tool_call_history = list(payload.get("tool_calls") or [])
            if "trajectory" in payload:
                self.trajectory = list(payload.get("trajectory") or [])
            self.token_usage = {
                str(key): int(value)
                for key, value in dict(payload.get("token_usage") or {}).items()
                if isinstance(value, int) and not isinstance(value, bool)
            }
            observations = [event for event in self.trajectory
                            if event.get("type") == "token_usage_observation"]
            self._live_usage_observations = list(observations)
            self.completion_blockers = [
                str(item)
                for item in list(payload.get("error_log") or [])
                if isinstance(item, str)
            ]
            token_usage_snapshot = dict(self.token_usage)
            tool_calls_snapshot = list(self.tool_call_history)
            trajectory_snapshot = list(self.trajectory)
        status = self._trial_status(payload.get("status"))
        metadata = dict(payload.get("metadata") or {})
        native_metrics = payload.get("worker_metrics_schema") == "worker_metrics_v1"
        metadata.update(worker_metrics_metadata(turn_count,
            ("complete" if turn_count is not None and isinstance(payload.get("tool_calls"), list)
             else "partial") if native_metrics else "legacy" if turn_count is not None else "unknown",
            "worker_metrics_v1" if native_metrics else "legacy"))
        metadata["token_usage_observation"] = summarize_usage_observations(
            observations,
            token_usage_snapshot,
        )
        return TrialResult(
            trial_id=payload.get("trial_id") or task_context.get("task_id", "unknown"),
            task_id=payload.get("task_id") or task_context.get("task_id", "unknown"),
            task_domain=self._task_domain(task_context.get("domain")),
            task_difficulty=self._task_difficulty(task_context.get("difficulty")),
            status=status,
            score=float(payload.get("score") or 0.0),
            verified=bool(payload.get("verified", False)),
            verifier_output=str(payload.get("verifier_output") or ""),
            tool_calls=tool_calls_snapshot,
            turn_count=turn_count,
            trajectory=trajectory_snapshot,
            model_used=str(payload.get("model_used") or self._model_name()),
            token_usage=token_usage_snapshot,
            error_log=[
                str(item)
                for item in list(payload.get("error_log") or [])
                if isinstance(item, str)
            ],
            metadata=metadata,
        )

    def _trial_status(self, raw: Any) -> TrialStatus:
        try:
            return TrialStatus(str(raw))
        except ValueError:
            return TrialStatus.ERROR

    def _todo_items_payload(self) -> list[dict[str, str]]:
        for tool_name in ("todo_read", "todo_write"):
            tool = self.tool_registry.get(tool_name)
            store = getattr(tool, "store", None)
            if store is None:
                continue
            return [
                {
                    "id": item.id,
                    "content": item.content,
                    "status": item.status,
                }
                for item in store.items
            ]
        return []

    def _prompt_policy_payload(self, task_context: dict[str, Any]) -> dict[str, str]:
        return {
            "tool_descriptions": self.tool_registry.render_descriptions(),
        }

    def _jsonable(self, value: Any) -> Any:
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, dict):
            return {str(key): self._jsonable(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._jsonable(item) for item in value]
        return value

    def _provider_messages(self) -> list[dict[str, Any]]:
        """Return a provider-valid copy of the conversation history."""
        repaired: list[dict[str, Any]] = []
        index = 0
        while index < len(self.messages):
            message = dict(self.messages[index])
            if message.get("role") == "assistant" and message.get("tool_calls"):
                expected = [
                    str(tool_call.get("id"))
                    for tool_call in message.get("tool_calls") or []
                    if tool_call.get("id")
                ]
                tool_results: list[dict[str, Any]] = []
                seen: set[str] = set()
                next_index = index + 1
                while next_index < len(self.messages):
                    candidate = dict(self.messages[next_index])
                    if candidate.get("role") != "tool":
                        break
                    tool_call_id = str(candidate.get("tool_call_id") or "")
                    if tool_call_id in expected and tool_call_id not in seen:
                        tool_results.append(candidate)
                        seen.add(tool_call_id)
                    next_index += 1
                    if len(seen) == len(expected):
                        break
                if expected and len(seen) == len(expected):
                    repaired.append(message)
                    repaired.extend(tool_results)
                    index = next_index
                    continue
                repaired.append(self._assistant_tool_calls_as_text(message, expected))
                index += 1
                continue
            if message.get("role") == "tool":
                repaired.append(self._orphan_tool_result_as_user_message(message))
                index += 1
                continue
            repaired.append(message)
            index += 1
        return repaired

    def _assistant_tool_calls_as_text(
        self,
        message: dict[str, Any],
        expected_tool_call_ids: list[str],
    ) -> dict[str, Any]:
        content = str(message.get("content") or "").strip()
        ids = ", ".join(expected_tool_call_ids) or "unknown"
        suffix = (
            "Provider protocol repair: omitted non-contiguous assistant "
            f"tool_calls from replay history. tool_call_ids={ids}."
        )
        return {
            "role": "assistant",
            "content": f"{content}\n\n{suffix}".strip(),
        }

    def _orphan_tool_result_as_user_message(
        self,
        message: dict[str, Any],
    ) -> dict[str, Any]:
        tool_call_id = str(message.get("tool_call_id") or "unknown")
        content = str(message.get("content") or "")
        return {
            "role": "user",
            "content": (
                "Provider protocol repair: preserved orphan tool result "
                f"as observation for tool_call_id={tool_call_id}.\n"
                f"{content[:4000]}"
            ),
        }

    def _model_name(self) -> str:
        return self.role_config.model if self.role_config is not None else self.config.model

    def _assistant_message_payload(
        self,
        message: Any,
        *,
        tool_calls: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "role": "assistant",
            "content": getattr(message, "content", None) or "",
        }
        if tool_calls is not None:
            payload["tool_calls"] = tool_calls
        reasoning_content = self._message_reasoning_content(message)
        if reasoning_content:
            payload["reasoning_content"] = reasoning_content
        return payload

    def _message_reasoning_content(self, message: Any) -> str | None:
        reasoning_content = getattr(message, "reasoning_content", None)
        if reasoning_content:
            return str(reasoning_content)
        provider_fields = getattr(message, "provider_specific_fields", None)
        if isinstance(provider_fields, dict) and provider_fields.get("reasoning_content"):
            return str(provider_fields["reasoning_content"])
        if hasattr(message, "model_dump"):
            data = message.model_dump()
            if data.get("reasoning_content"):
                return str(data["reasoning_content"])
            provider_fields = data.get("provider_specific_fields")
            if isinstance(provider_fields, dict) and provider_fields.get("reasoning_content"):
                return str(provider_fields["reasoning_content"])
        return None

    def snapshot_live_usage_state(self) -> tuple[dict[str, int], dict[str, Any] | None]:
        """Atomically snapshot live cumulative token_usage and its observation summary."""
        with self._live_state_lock:
            usage = dict(self.token_usage)
            if not self._live_usage_observations:
                return usage, None
            obs = summarize_usage_observations(
                list(self._live_usage_observations),
                usage,
            )
            return usage, obs

    def live_token_usage_observation(self) -> dict[str, Any] | None:
        """Return the live v1 usage observation summary for completed LLM calls."""
        return self.snapshot_live_usage_state()[1]

    def _append_trajectory(self, event: dict[str, Any]) -> None:
        """Record one trajectory event and opportunistically persist it live."""
        # Lock order: always acquire _live_state_lock before trajectory_event_sink
        # (which acquires adapter._trajectory_lock) so cancellation snapshots see
        # consistent token_usage, _live_usage_observations, and _live_events.
        with self._live_state_lock:
            self.trajectory.append(event)
            if event.get("type") == "token_usage_observation":
                self._live_usage_observations.append(event)
                cum_usage = event.get("cumulative_usage")
                if isinstance(cum_usage, dict):
                    self.token_usage = {
                        str(key): value
                        for key, value in cum_usage.items()
                        if key in {"input", "cache", "output"}
                        and type(value) is int
                        and 0 <= value <= 2**63 - 1
                    }
                else:
                    for unknown_key in event.get("unknown_fields") or ():
                        self.token_usage.pop(str(unknown_key), None)
            if event.get("type") in {"tool_call", "completion_verification", "entrypoint_scan"} \
                    and {"tool", "args", "success"} <= event.keys():
                outcome = {key: value for key, value in event.items() if key != "type"}
                outcome["output"] = _truncate(str(outcome.get("output") or ""), 2000)
                self.tool_call_history.append(outcome)
            if self.trajectory_event_sink is None:
                return
            try:
                self.trajectory_event_sink(event)
            except Exception:
                return

    def _usage_value(self, usage: Any, key: str) -> int | None:
        if isinstance(usage, dict):
            value = usage.get(key)
        else:
            value = getattr(usage, key, None)
        return int(value) if isinstance(value, int) else None

    def _task_domain(self, raw: Any):
        from hl.types import TaskDomain

        try:
            return TaskDomain(str(raw))
        except ValueError:
            if str(raw).lower() == "security":
                return TaskDomain.SECURITY
            return TaskDomain.SOFTWARE_ENGINEERING

    def _task_difficulty(self, raw: Any):
        from hl.types import TaskDifficulty

        try:
            return TaskDifficulty(str(raw))
        except ValueError:
            return TaskDifficulty.MEDIUM


def _tool_argument_search_text(tool_name: str, args: dict[str, Any]) -> str | None:
    if tool_name == "bash":
        command = args.get("command")
        return str(command) if isinstance(command, str) else None
    if tool_name in {"read", "grep", "glob"}:
        parts = [
            str(value)
            for key in ("file_path", "path", "pattern", "query", "glob")
            if isinstance((value := args.get(key)), str)
        ]
        return " ".join(parts) if parts else None
    return None


def _looks_like_verifier_artifact_search(text: str) -> bool:
    lowered = text.lower()
    return any(
        re.search(rf"(?<![\w./-]){re.escape(marker)}(?:/|(?![\w./-]))", lowered)
        for marker in ("/logs/verifier", "/tmp/hl-verifier-cache")
    )


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    if max_chars <= 3:
        return text[:max_chars]
    return text[: max_chars - 3] + "..."
