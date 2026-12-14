"""Custom Harbor adapter entrypoint for the self-owned HL Worker.

Harbor imports this class through:

    --agent bench.harbor_adapter:HLWorkerHarborAgent

The adapter keeps Codex/Forge/Claude Code out of the evaluated Worker path.
It runs this repository's ``HLAgent`` host-side while dispatching tools into the
TerminalBench environment through Harbor's ``BaseEnvironment`` API.
"""

from __future__ import annotations

import asyncio
import base64
from contextlib import nullcontext
import json
import math
import os
import re
import shlex
import time
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Any
from uuid import uuid4

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.models.agent.context import AgentContext

from bench.agent import HLAgent
from bench.usage import USAGE_SCHEMA, recover_usage_from_trajectory
from bench.worker_metrics import valid_turn_count, worker_metrics_metadata
from hl.types import TrialResult
from harness.config import HarnessConfig, ReasoningConfig, RoleModelConfig
from harness.tools.base import (
    ToolDef,
    ToolResult,
    ToolSchema,
    operation_timeout_metadata,
    policy_guard_metadata,
)
from harness.tools.host_memory_guard import (
    host_memory_access_reason,
    host_memory_block_metadata,
    host_memory_blocked_error,
)
from harness.tools.leaderboard_guard import prohibited_command_reason, prohibited_path_reason
from harness.tools.registry import ToolRegistry
from harness.tools.shell import (
    background_package_command_reason,
    broad_proc_scan_command_reason,
    broad_root_find_command_reason,
    deliverable_size_cap_write_reason,
    external_agent_command_reason,
    heavy_graphics_runtime_install_reason,
    heavy_scientific_dependency_install_reason,
    large_toolchain_install_command_reason,
    manual_deb_dependency_chase_reason,
    manual_dependency_download_reason,
    package_manager_timeout_cap,
    scripted_package_manager_command_reason,
    shell_semantic_failure_kind,
    staged_dependency_script_reason,
)
from harness.tools.todo import TodoReadTool, TodoStore, TodoWriteTool
from harness.tools.verify import verify_semantic_failure_error, verify_semantic_failure_kind
from harness.tools.goal import GoalReadTool
from harness.tools.done import DoneTool


TERMINAL_ENVIRONMENT_UNAVAILABLE_PATTERNS = (
    'service "main" is not running',
    "service 'main' is not running",
    "container is not running",
    "container not running",
    "no such container",
    "cannot connect to the docker daemon",
)


def _terminal_environment_unavailable_text(
    output: str,
    error: str,
    *,
    return_code: int | None = None,
) -> str:
    if return_code == 0:
        return ""
    text = "\n".join(part for part in [error, output] if part)
    lowered = text.lower()
    if not any(pattern in lowered for pattern in TERMINAL_ENVIRONMENT_UNAVAILABLE_PATTERNS):
        return ""
    first_line = next(
        (line.strip() for line in text.splitlines() if line.strip()),
        "TerminalBench environment unavailable.",
    )
    return (
        "TerminalBench task environment became unavailable. Record this as hard "
        "environment evidence for Harbor/outer-loop handling; do not retry the "
        f"same tool calls in this dead service. First observation: {first_line[:500]}"
    )


_PREVIOUS_ERROR_HIDDEN_VERIFIER_RE = re.compile(
    r"(?:(?:^|[\s\"'`(\[=:;,])(?:/tests(?:/|[\s\"'`)\]:;,]|$)|/solutions?(?:/|[\s\"'`)\]:;,]|$))|"
    r"terminal[-_]?bench[-_]?tasks|"
    r"terminal[-_]?bench/[^\s;]+/(?:tests|solutions?|task\.toml)|"
    r"verifier_output|verifier/reward|reward\.txt|test_outputs\.py|tests/test\.sh|"
    r"test-(?:stdout|stderr)\.txt|(?:^|[\s\]])##\s+\S+|"
    r"\{\s*\"reward\"\s*:|"
    r"\bfailed\s+test_[^\s]+|::test_[A-Za-z0-9_]+|"
    r"\bpytest\b|\bassertionerror\b)",
    re.IGNORECASE,
)
_PREVIOUS_ERROR_VERIFIER_FAILURE_RE = re.compile(
    r"(?:^|;\s*)verifier_failure=.*?"
    r"(?=;\s*(?:agent_contribution=|reusable_mechanism=|"
    r"Failure mechanism detail:|Observed policy recurrence:|"
    r"Historical dependency/toolchain|loop_stop_condition=|"
    r"time_round_token_limit_driven=)|$)",
    re.IGNORECASE | re.DOTALL,
)
_PREVIOUS_ERROR_HOST_PATH_RE = re.compile(
    r"(?:(?<![A-Za-z0-9_])/(?:root|home|Users|tmp|var|etc|opt|srv|private|host)/[^\s;,'\"<>)}\]]+|"
    r"(?<![A-Za-z0-9_/])(?:\.{0,2}/)?(?:trials/(?:runs|summaries|analysis|diffs|regressions|goals|submissions|memory|cache)|jobs)/[^\s;,'\"<>)}\]]+|"
    r"[A-Za-z]:\\[^\s;,'\"<>)}\]]+)"
)
_PREVIOUS_ERROR_SECRET_RE = re.compile(
    r"(?:(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{12,}|"
    r"bearer\s+[A-Za-z0-9._~+/-]{8,}|"
    r"\b(?:api[_-]?key|access[_-]?token|secret[_-]?key|password)\s*[:=]\s*[^\s;,]+)",
    re.IGNORECASE,
)
_PREVIOUS_ERROR_LESSON_TASK_RE = re.compile(
    r"^Historical analysis lesson from [^\s:]+ for ((?:[^:\s;]|::)+)\s*:"
)


def _lesson_matches_task(lesson_task: str, expected_task: str) -> bool:
    lt = str(lesson_task or "").strip()
    et = str(expected_task or "").strip()
    if not et or et.lower() == "unknown" or not lt:
        return True
    if lt == et:
        return True
    if lt.endswith(f"/{et}") or lt.endswith(f"::{et}"):
        return True
    if et.endswith(f"/{lt}") or et.endswith(f"::{lt}"):
        return True
    return False


def sanitize_worker_previous_errors(
    raw_entries: Any,
    *,
    task_id: str = "",
    max_items: int = 6,
    max_chars_per_item: int = 500,
    max_total_chars: int = 2400,
) -> list[str]:
    """Filter and bound same-task previous errors/lessons for Worker context.

    Drops hidden verifier content and other-task analysis lessons, redacts host
    filesystem paths and credential-like tokens, and bounds injected text length.
    """
    if raw_entries is None:
        return []
    entries: list[Any]
    if isinstance(raw_entries, str):
        text = raw_entries.strip()
        if not text:
            return []
        try:
            decoded = json.loads(text)
        except json.JSONDecodeError:
            entries = [text]
        else:
            entries = decoded if isinstance(decoded, list) else [decoded]
    elif isinstance(raw_entries, (list, tuple)):
        entries = list(raw_entries)
    else:
        return []

    expected_task = str(task_id or "").strip()
    sanitized: list[str] = []
    seen: set[str] = set()
    total_chars = 0

    for item in entries:
        raw_text = str(item or "").strip()
        if not raw_text:
            continue
        lesson_match = _PREVIOUS_ERROR_LESSON_TASK_RE.match(raw_text)
        if lesson_match and not _lesson_matches_task(lesson_match.group(1), expected_task):
            continue

        # Strip verifier_failure=... across embedded semicolons up to the next
        # structured lesson field boundary (or end of string).
        stripped_text = _PREVIOUS_ERROR_VERIFIER_FAILURE_RE.sub("", raw_text).strip(" ;")
        if not stripped_text:
            continue
        # Drop non-lesson raw entries that carry hidden verifier traces/outputs.
        if not lesson_match and _PREVIOUS_ERROR_HIDDEN_VERIFIER_RE.search(stripped_text):
            continue

        kept_clauses: list[str] = []
        for clause in stripped_text.split(";"):
            cleaned_clause = " ".join(clause.split()).strip()
            if not cleaned_clause:
                continue
            if cleaned_clause.lower().startswith("verifier_failure="):
                continue
            if _PREVIOUS_ERROR_HIDDEN_VERIFIER_RE.search(cleaned_clause):
                continue
            cleaned_clause = _PREVIOUS_ERROR_SECRET_RE.sub("[REDACTED]", cleaned_clause)
            cleaned_clause = _PREVIOUS_ERROR_HOST_PATH_RE.sub(
                "[host-path-redacted]",
                cleaned_clause,
            )
            kept_clauses.append(cleaned_clause)
        if not kept_clauses:
            continue

        candidate = "; ".join(kept_clauses)
        if len(candidate) > max_chars_per_item:
            candidate = candidate[: max_chars_per_item - 3].rstrip() + "..."
        if candidate in seen:
            continue
        if total_chars + len(candidate) > max_total_chars:
            remaining = max_total_chars - total_chars
            if remaining < 32:
                break
            candidate = candidate[: remaining - 3].rstrip() + "..."
        seen.add(candidate)
        sanitized.append(candidate)
        total_chars += len(candidate)
        if len(sanitized) >= max_items:
            break
    return sanitized


def _terminal_environment_marker(output: str, error: str) -> str:
    text = "\n".join(part for part in [error, output] if part).lower()
    for pattern in TERMINAL_ENVIRONMENT_UNAVAILABLE_PATTERNS:
        if pattern in text:
            return pattern
    return ""


def _terminal_environment_first_observation(output: str, error: str) -> str:
    text = "\n".join(part for part in [error, output] if part)
    return next(
        (line.strip() for line in text.splitlines() if line.strip()),
        "TerminalBench environment unavailable.",
    )[:500]


def terminal_environment_unavailable_metadata(
    output: str,
    error: str,
    **extra: Any,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "terminal_environment_unavailable": True,
        "hard_environment_evidence": True,
        "terminal_environment_hard_evidence": True,
        "terminal_environment_unavailable_stop_condition": False,
        "terminal_environment_recovery_stop_condition": False,
        "loop_stop_condition": False,
        "worker_loop_stop_condition": False,
        "master_loop_stop_condition": False,
        "sub_agent_loop_stop_condition": False,
        "time_round_token_limit_driven": False,
        "terminal_environment_marker": _terminal_environment_marker(output, error),
        "terminal_environment_first_observation": _terminal_environment_first_observation(
            output,
            error,
        ),
        "terminal_environment_evidence_source": "harbor_environment_exec",
    }
    metadata.update(extra)
    return metadata


def _terminal_environment_unavailable_result(
    *,
    output: str,
    stderr: str,
    message: str,
    **metadata: Any,
) -> ToolResult:
    return ToolResult(
        success=False,
        output=output,
        error=message,
        metadata=terminal_environment_unavailable_metadata(output, stderr, **metadata),
    )


def _looks_like_missing_python(error: str, output: str = "") -> bool:
    lowered = "\n".join(part for part in [error, output] if part).lower()
    return "python3" in lowered and (
        "not found" in lowered
        or "no such file or directory" in lowered
        or "command not found" in lowered
    )


def _exception_output_parts(exc: BaseException) -> tuple[str, str]:
    for candidate in (
        exc,
        getattr(exc, "__cause__", None),
        getattr(exc, "__context__", None),
    ):
        if candidate is None:
            continue
        stdout = getattr(candidate, "stdout", "") or ""
        stderr = getattr(candidate, "stderr", "") or ""
        if stdout or stderr:
            return str(stdout), str(stderr)
    return "", ""


class HarborEnvironmentTool(ToolDef):
    """Synchronous ToolDef wrapper over Harbor's async environment API."""

    def __init__(
        self,
        *,
        environment: BaseEnvironment,
        loop: asyncio.AbstractEventLoop,
        cwd: str | None = None,
        timeout_seconds: float = 120.0,
    ) -> None:
        self.environment = environment
        self.loop = loop
        self.cwd = cwd
        self.timeout_seconds = timeout_seconds

    def _bounded_timeout(self, requested: float | str | None = None) -> tuple[float, str]:
        if requested in (None, ""):
            return float(self.timeout_seconds), ""
        try:
            requested_timeout = float(requested)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"timeout must be a positive number, got {requested!r}") from exc
        if requested_timeout <= 0:
            raise ValueError(f"timeout must be positive, got {requested_timeout:g}")
        effective = min(requested_timeout, float(self.timeout_seconds))
        if effective < requested_timeout:
            return (
                effective,
                (
                    f"Requested timeout {requested_timeout:g}s was capped at "
                    f"{effective:g}s by the Worker operation timeout policy."
                ),
            )
        return effective, ""

    def _effective_shell_timeout(
        self,
        command: str,
        requested: float | str | None = None,
    ) -> tuple[float, str]:
        effective, timeout_note = self._bounded_timeout(requested)
        package_timeout, package_note = package_manager_timeout_cap(command, effective)
        notes = [note for note in [timeout_note, package_note] if note]
        return package_timeout, " ".join(notes)

    def _annotate_output(self, output: str, note: str) -> str:
        if not note:
            return output
        return f"{note}\n{output}" if output else note

    def _tool_result_from_exec(
        self,
        result: ExecResult,
        *,
        force_success: bool = False,
        default_output: str = "",
    ) -> ToolResult:
        output = result.stdout or default_output
        error = result.stderr or ("" if result.return_code == 0 else f"exit code: {result.return_code}")
        unavailable = _terminal_environment_unavailable_text(
            output,
            error,
            return_code=result.return_code,
        )
        if unavailable:
            return _terminal_environment_unavailable_result(
                output=output,
                stderr=error,
                message=unavailable,
                exit_code=result.return_code,
            )
        return ToolResult(
            success=force_success or result.return_code == 0,
            output=output,
            error=error,
            metadata={"exit_code": result.return_code},
        )

    def _exec(
        self,
        command: str,
        *,
        timeout: float | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        timeout = timeout or self.timeout_seconds
        future = asyncio.run_coroutine_threadsafe(
            self.environment.exec(
                command,
                cwd=self.cwd,
                env=env,
                timeout_sec=int(timeout),
            ),
            self.loop,
        )
        # The timeout belongs to Harbor's environment exec call; the host-side
        # wait must not become a separate master/sub-agent/Worker stop condition.
        return future.result()

    def _read_text_for_file_policy(self, file_path: str) -> str | None:
        result = self._read_text_result_for_file_policy(file_path)
        if result is None:
            return None
        if result.success:
            return result.output
        if "file not found" in "\n".join(
            part.lower() for part in [result.output or "", result.error or ""]
        ):
            return ""
        if result.metadata.get("terminal_environment_unavailable"):
            return None
        return None

    def _read_text_result_for_file_policy(self, file_path: str) -> ToolResult | None:
        script = (
            "import os, pathlib\n"
            "p = pathlib.Path(os.environ['HL_FILE_PATH'])\n"
            "if not p.exists(): raise SystemExit('File not found')\n"
            "if p.is_dir(): raise SystemExit('Path is a directory')\n"
            "print(p.read_text(errors='replace'), end='')\n"
        )
        result = self._exec(
            f"python3 -c {shlex.quote(script)}",
            env={"HL_FILE_PATH": file_path},
        )
        output = result.stdout or ""
        error = result.stderr or ("" if result.return_code == 0 else f"exit code: {result.return_code}")
        unavailable = _terminal_environment_unavailable_text(
            output,
            error,
            return_code=result.return_code,
        )
        if unavailable:
            return _terminal_environment_unavailable_result(
                output=output,
                stderr=error,
                message=unavailable,
                exit_code=result.return_code,
            )
        if result.return_code == 0:
            return ToolResult(success=True, output=output, error="")
        if "file not found" in "\n".join(
            part.lower() for part in [output, error]
        ):
            return ToolResult(success=False, output=output, error=error)
        if _looks_like_missing_python(error, output):
            return self._read_text_result_for_file_policy_without_python(file_path)
        return ToolResult(success=False, output=output, error=error)

    def _read_text_for_file_policy_without_python(self, file_path: str) -> str | None:
        result = self._read_text_result_for_file_policy_without_python(file_path)
        if result is None:
            return None
        if result.success:
            return result.output
        if "file not found" in "\n".join(
            part.lower() for part in [result.output or "", result.error or ""]
        ):
            return ""
        return None

    def _read_text_result_for_file_policy_without_python(
        self,
        file_path: str,
    ) -> ToolResult | None:
        script = (
            "set -eu\n"
            "p=${HL_FILE_PATH:?}\n"
            "[ -e \"$p\" ] || { echo 'File not found' >&2; exit 1; }\n"
            "[ ! -d \"$p\" ] || { echo 'Path is a directory' >&2; exit 1; }\n"
            "cat \"$p\"\n"
        )
        result = self._exec(
            f"sh -c {shlex.quote(script)}",
            env={"HL_FILE_PATH": file_path},
        )
        output = result.stdout or ""
        error = result.stderr or ("" if result.return_code == 0 else f"exit code: {result.return_code}")
        unavailable = _terminal_environment_unavailable_text(
            output,
            error,
            return_code=result.return_code,
        )
        if unavailable:
            return _terminal_environment_unavailable_result(
                output=output,
                stderr=error,
                message=unavailable,
                exit_code=result.return_code,
            )
        if result.return_code == 0:
            return ToolResult(success=True, output=output, error="")
        if "file not found" in "\n".join(
            part.lower() for part in [output, error]
        ):
            return ToolResult(success=False, output=output, error=error)
        return ToolResult(success=False, output=output, error=error)

    def execute(self, **kwargs: Any) -> ToolResult:
        raise NotImplementedError

    def get_schema(self) -> ToolSchema:
        raise NotImplementedError


class HarborShellTool(HarborEnvironmentTool):
    name = "bash"
    version = "0.1.0"
    description = (
        "Execute a bash command inside the TerminalBench task environment. "
        "Use this as the universal adapter for tests, file inspection, package "
        "commands, and task-specific programs. Keep commands bounded and "
        "observable; split long builds, searches, or experiments into smaller "
        "steps so a timeout produces actionable evidence. Do not access the "
        "Terminal-Bench website, Terminal-Bench GitHub repository, or "
        "Harbor/Terminal-Bench internals during evaluation."
    )

    def get_schema(self) -> ToolSchema:
        return ToolSchema(
            description=self.description,
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Bash command to run."},
                    "timeout": {"type": "number", "description": "Timeout in seconds."},
                },
                "required": ["command"],
            },
        )

    def execute(self, command: str, timeout: float | None = None, **_: Any) -> ToolResult:
        prohibited_reason = prohibited_command_reason(command)
        if prohibited_reason:
            return ToolResult(
                success=False,
                output="",
                error=f"Leaderboard integrity guard blocked command: {prohibited_reason}.",
                metadata=policy_guard_metadata("leaderboard_integrity_guard"),
            )
        if host_memory_access_reason(command):
            return ToolResult(
                success=False,
                output="",
                error=host_memory_blocked_error(command),
                metadata=host_memory_block_metadata(),
            )
        external_agent_reason = external_agent_command_reason(command)
        if external_agent_reason:
            return ToolResult(
                success=False,
                output="",
                error=(
                    "Worker shell policy blocked command: "
                    f"{external_agent_reason}. Keep agent creation in the master "
                    "campaign orchestrator and solve the task with this Worker loop."
                ),
                metadata=policy_guard_metadata(
                    "nested_sub_agent_creation_guard",
                    sub_agent_creation_guard=True,
                    nested_sub_agent_creation_allowed=False,
                    only_master_loop_may_create_sub_agents=True,
                    sub_agent_creation_loop_stop_condition=False,
                    nested_sub_agent_creation_stop_condition=False,
                ),
            )
        background_reason = background_package_command_reason(command)
        if background_reason:
            return ToolResult(
                success=False,
                output="",
                error=(
                    "Worker shell policy blocked command: "
                    f"{background_reason}. Run one foreground, bounded install/download "
                    "step with visible output, or pivot to an existing dependency-free "
                    "implementation path."
                ),
                metadata=policy_guard_metadata("background_package_command_guard"),
            )
        manual_download_reason = manual_dependency_download_reason(command)
        if manual_download_reason:
            return ToolResult(
                success=False,
                output="",
                error=(
                    "Worker shell policy blocked command: "
                    f"{manual_download_reason}. Use an existing installed or cached "
                    "artifact, one foreground package-manager command capped by policy, "
                    "or a dependency-free implementation plus a short visible check."
                ),
                metadata=policy_guard_metadata("manual_dependency_download_guard"),
            )
        scripted_package_reason = scripted_package_manager_command_reason(command)
        if scripted_package_reason:
            return ToolResult(
                success=False,
                output="",
                error=(
                    "Worker shell policy blocked command: "
                    f"{scripted_package_reason}. Use a visible foreground package-manager "
                    "step capped by policy only when it is truly necessary, or pivot to an "
                    "existing installed/cached artifact or dependency-free implementation."
                ),
                metadata=policy_guard_metadata("scripted_package_manager_guard"),
            )
        heavy_science_reason = heavy_scientific_dependency_install_reason(command)
        if heavy_science_reason:
            return ToolResult(
                success=False,
                output="",
                error=(
                    "Worker shell policy blocked command: "
                    f"{heavy_science_reason}. Use an existing installed/cached "
                    "artifact, inspect the task for a smaller explicit requirement, "
                    "or implement a dependency-free/sampled path plus a short visible check."
                ),
                metadata=policy_guard_metadata("heavy_scientific_dependency_guard"),
            )
        graphics_runtime_reason = heavy_graphics_runtime_install_reason(command)
        if graphics_runtime_reason:
            return ToolResult(
                success=False,
                output="",
                error=(
                    "Worker shell policy blocked command: "
                    f"{graphics_runtime_reason}. Re-read the visible image/mask/output "
                    "contract, use already installed lightweight libraries or Python "
                    "stdlib where possible, and produce the smallest dependency-light "
                    "CV artifact plus a short shape/path check."
                ),
                metadata=policy_guard_metadata("heavy_graphics_runtime_dependency_guard"),
            )
        large_toolchain_reason = large_toolchain_install_command_reason(command)
        if large_toolchain_reason:
            return ToolResult(
                success=False,
                output="",
                error=(
                    "Worker shell policy blocked command: "
                    f"{large_toolchain_reason}. Use an existing compiler/toolchain, "
                    "build the smallest object with installed tools, inspect task-provided "
                    "build scripts for direct flags, or implement a dependency-free path "
                    "with a short visible check."
                ),
                metadata=policy_guard_metadata("large_toolchain_install_guard"),
            )
        manual_deb_reason = manual_deb_dependency_chase_reason(command)
        if manual_deb_reason:
            return ToolResult(
                success=False,
                output="",
                error=(
                    "Worker shell policy blocked command: "
                    f"{manual_deb_reason}. Use an existing installed/cached artifact, "
                    "inspect the task for a smaller explicit requirement, or implement "
                    "a dependency-free path plus a short visible check."
                ),
                metadata=policy_guard_metadata("manual_deb_dependency_chase_guard"),
            )
        broad_find_reason = broad_root_find_command_reason(command)
        if broad_find_reason:
            return ToolResult(
                success=False,
                output="",
                error=(
                    "Worker shell policy blocked command: "
                    f"{broad_find_reason}. Narrow the search to /app, /tmp, "
                    "or another task-relevant prefix, or add -maxdepth before "
                    "expanding the search."
                ),
                metadata=policy_guard_metadata("broad_root_find_guard"),
            )
        broad_proc_reason = broad_proc_scan_command_reason(command)
        if broad_proc_reason:
            return ToolResult(
                success=False,
                output="",
                error=(
                    "Worker shell policy blocked command: "
                    f"{broad_proc_reason}. Use ps, pgrep, pidof, /proc/net, "
                    "or a specific known PID instead of scanning every process."
                ),
                metadata=policy_guard_metadata("broad_proc_scan_guard"),
            )
        try:
            effective_timeout, timeout_note = self._effective_shell_timeout(command, timeout)
        except ValueError as exc:
            return ToolResult(success=False, output="", error=str(exc))
        start = time.time()
        try:
            result = self._exec(command, timeout=effective_timeout)
        except Exception as exc:
            if "Timeout" in type(exc).__name__ or "timed out" in str(exc).lower():
                stdout, stderr = _exception_output_parts(exc)
                elapsed_ms = (time.time() - start) * 1000
                return ToolResult(
                    success=False,
                    output=stdout,
                    error=(
                        f"Command timed out after {effective_timeout:g}s. "
                        f"{timeout_note + ' ' if timeout_note else ''}"
                        "Do not repeat the same long command unchanged; inspect partial "
                        "state, reduce scope, add progress output, or choose a faster "
                        "strategy while continuing the Worker loop."
                    ),
                    duration_ms=elapsed_ms,
                    metadata=operation_timeout_metadata(
                        timeout_seconds=effective_timeout,
                        requested_timeout_seconds=timeout,
                        timeout_capped=bool(timeout_note),
                        elapsed_ms=elapsed_ms,
                        stdout=stdout,
                        stderr=stderr,
                        telemetry_source="harbor_shell",
                    ),
                )
            return ToolResult(success=False, output="", error=str(exc))
        output = result.stdout or ""
        if result.stderr:
            output = f"{output}\n[stderr]\n{result.stderr}" if output else result.stderr
        unavailable = _terminal_environment_unavailable_text(
            output,
            "",
            return_code=result.return_code,
        )
        if unavailable:
            return _terminal_environment_unavailable_result(
                output=self._annotate_output(output, timeout_note),
                stderr=result.stderr or "",
                message=unavailable,
                exit_code=result.return_code,
                timeout_seconds=effective_timeout,
                requested_timeout_seconds=timeout,
                timeout_capped=bool(timeout_note),
                operation_timeout_stop_condition=False,
                timeout_seconds_stop_condition=False,
            )
        semantic_failure = self._semantic_failure_kind(
            output,
            command=command,
            returncode=result.return_code,
        )
        metadata = {
            "exit_code": result.return_code,
            "timeout_seconds": effective_timeout,
            "requested_timeout_seconds": timeout,
            "timeout_capped": bool(timeout_note),
            "operation_timeout_stop_condition": False,
            "timeout_seconds_stop_condition": False,
            "loop_stop_condition": False,
        }
        if semantic_failure:
            metadata.update(
                {
                    "semantic_failure_detected": True,
                    "semantic_failure_kind": semantic_failure,
                }
            )
        success = result.return_code == 0 and semantic_failure is None
        error = ""
        if semantic_failure:
            error = self._semantic_failure_error(semantic_failure, result.return_code)
        elif result.return_code != 0:
            error = f"exit code: {result.return_code}"
        return ToolResult(
            success=success,
            output=self._annotate_output(output, timeout_note),
            error=error,
            metadata=metadata,
        )

    def _semantic_failure_kind(
        self,
        output: str,
        command: str,
        returncode: int,
    ) -> str | None:
        return shell_semantic_failure_kind(
            output,
            command=command,
            returncode=returncode,
        )

    def _semantic_failure_error(self, semantic_failure: str, returncode: int) -> str:
        if semantic_failure == "large_graphics_runtime_install_plan":
            prefix = f"exit code: {returncode}; " if returncode != 0 else ""
            return prefix + (
                "package manager output indicates a large graphics/CV runtime "
                "install plan; stop this Mesa/OpenGL/Vulkan/OpenCV path and pivot "
                "to an existing lightweight image dependency, Python stdlib parsing, "
                "or a dependency-light artifact that satisfies the visible output contract."
            )
        if semantic_failure == "large_toolchain_install_plan":
            prefix = f"exit code: {returncode}; " if returncode != 0 else ""
            return prefix + (
                "package manager output indicates a large compiler/toolchain "
                "install plan; stop this install path and pivot to an existing "
                "toolchain, smaller build target, or dependency-free implementation."
            )
        if semantic_failure == "large_package_install_plan":
            prefix = f"exit code: {returncode}; " if returncode != 0 else ""
            return prefix + (
                "package manager output indicates a large transitive package "
                "install plan; stop this dependency-expansion path and pivot to "
                "an existing installed/cached artifact, smaller explicit "
                "requirement, or dependency-free implementation plus a short "
                "visible check."
            )
        if semantic_failure == "masked_build_test_failure":
            return (
                "build/test output indicates failure despite shell exit status; "
                "inspect stdout/stderr and repair before completion."
            )
        if semantic_failure == "network_probe_tool_missing":
            return (
                "network probe output indicates the requested probe tool is missing "
                "despite shell exit status; treat this as reachability-probe evidence, "
                "use an installed probe such as Python urllib when needed, and do not "
                "repeat the same missing-tool command."
            )
        if semantic_failure == "heavy_ml_cv_import_failure":
            prefix = f"exit code: {returncode}; " if returncode != 0 else ""
            return prefix + (
                "heavy ML/CV import output indicates missing native or model "
                "dependencies despite shell exit status; keep torch, mobile_sam, "
                "cv2, PIL/Pillow, numpy, and pandas behind optional/lazy imports, "
                "then pivot to dependency-light artifact and CSV/image contract "
                "checks before more package installation."
            )
        if semantic_failure == "numpy_eigensolver_failure":
            prefix = f"exit code: {returncode}; " if returncode != 0 else ""
            return prefix + (
                "NumPy eigensolver output indicates complex dtype handling failed "
                "despite shell exit status; repair eigen.py using available NumPy, "
                "handle complex eigenpairs without float64 in-place subtraction, "
                "normalize eigenvectors, check residuals, and run small diagonal, "
                "random, and eval.py checks before any SciPy/compiler install path."
            )
        if semantic_failure == "numpy_eigensolver_speed_threshold_failure":
            prefix = f"exit code: {returncode}; " if returncode != 0 else ""
            return prefix + (
                "NumPy eigensolver verifier output indicates the candidate is "
                "slower than the reference despite shell exit status; optimize "
                "eigen.py for the visible small float64 matrix sizes, preserve "
                "correct eigenpair normalization/residual checks, benchmark sizes "
                "2-10 with the task's timing harness, and avoid SciPy/compiler "
                "dependency paths unless already available."
            )
        if semantic_failure == "single_file_deliverable_directory_contract":
            prefix = f"exit code: {returncode}; " if returncode != 0 else ""
            return prefix + (
                "verifier output indicates a single-file deliverable directory "
                "contract failure despite shell exit status; create /app/polyglot "
                "early when required, keep exactly the expected main.rs or "
                "main.py.c in that final directory, move scratch probes, "
                "compiled binaries, object files, and test_* artifacts outside "
                "it, then rerun the os.listdir exact-file-list check and visible "
                "compiler/interpreter commands against the final file only."
            )
        if semantic_failure == "gpt2_codegolf_text_contract":
            prefix = f"exit code: {returncode}; " if returncode != 0 else ""
            return prefix + (
                "verifier output indicates the GPT2 codegolf text contract failed "
                "despite shell exit status; preserve /app/gpt2.c, keep it under "
                "5000 bytes, compile with gcc -O3 /app/gpt2.c -lm, then run "
                "/app/a.out gpt2-124M.ckpt vocab.bpe 'THIS SOFTWARE IS PROVIDED "
                "\"AS IS\", WITHOUT' and verify stdout contains WARRANTY OF ANY "
                "KIND, EXPRESS OR IMPLIED as valid UTF-8 continuation text rather "
                "than repeated token ids, escaped binary garbage, prompt-only "
                "output, or a 90s timeout."
            )
        if semantic_failure == "structured_csv_table_contract":
            prefix = f"exit code: {returncode}; " if returncode != 0 else ""
            return prefix + (
                "verifier output indicates a structured CSV/table contract "
                "failure despite shell exit status; preserve the exact CSV "
                "output path and schema, then run one focused readback check "
                "with pandas pd.read_csv or stdlib csv.DictReader/csv.reader "
                "that verifies header/column order, exact row count, key or "
                "identifier values, blank-vs-nonblank cells, numeric/text "
                "formatting, and expected keyed row content before broad "
                "document, image, data parsing, or package expansion."
            )
        if semantic_failure == "missing_output_artifact_contract":
            prefix = f"exit code: {returncode}; " if returncode != 0 else ""
            return prefix + (
                "verifier output indicates a missing output artifact contract "
                "failure despite shell exit status; create or repair the exact "
                "verifier-named /app artifact path first, then run one tiny "
                "existence or shape check such as test -s, Path(...).exists(), "
                "file, head, wc, json.load, csv reader, or a format-specific "
                "parser before broad solver rewrites, package installation, "
                "full validation, or artifact-wide searches."
            )
        if semantic_failure == "dna_insert_primer_pair_contract":
            prefix = f"exit code: {returncode}; " if returncode != 0 else ""
            return prefix + (
                "verifier output indicates DNA insert primer-pair contract failure "
                "despite shell exit status; preserve /app/primers.fasta and run one "
                "focused parser checking exactly 4 FASTA lines, ATCG-only "
                "forward/reverse primers, primers_concat = rc(rev_primer) + "
                "fwd_primer, inserted DNA placement, annealed overlaps 15..45 nt, "
                "vector suffix/prefix matches, Tm 58..72 C, and forward/reverse "
                "Tm delta <=5 before primer3/toolchain/package expansion."
            )
        if semantic_failure == "dna_assembly_primer_contract":
            prefix = f"exit code: {returncode}; " if returncode != 0 else ""
            return prefix + (
                "verifier output indicates DNA assembly primer contract failure "
                "despite shell exit status; preserve /app/primers.fasta and run one "
                "focused parser/checker for exact required two-line FASTA entries "
                "and headers, ATCG-only sequences, at least one clamp before "
                "ggtctc/BsaI, the four-base overhang immediately after the BsaI "
                "site, and parse_bsai_primer/make_fragment semantics before broad "
                "primer redesign or dependency setup."
            )
        prefix = f"exit code: {returncode}; " if returncode != 0 else ""
        return prefix + (
            "package manager output indicates failure despite shell exit status; "
            "inspect stdout/stderr and switch recovery strategy."
        )


class HarborVerifyTool(HarborShellTool):
    name = "verify"
    version = "0.1.0"
    description = (
        "Run a bounded verification or sanity-check command inside the "
        "TerminalBench task environment before declaring the task ready for "
        "Harbor verification. This does not decide benchmark pass/fail."
    )

    def _semantic_failure_kind(
        self,
        output: str,
        command: str,
        returncode: int,
    ) -> str | None:
        return verify_semantic_failure_kind(
            output,
            command=command,
            returncode=returncode,
        )

    def _semantic_failure_error(self, semantic_failure: str, returncode: int) -> str:
        return verify_semantic_failure_error(semantic_failure, returncode)


class HarborFileReadTool(HarborEnvironmentTool):
    name = "read"
    version = "0.1.0"
    description = "Read a text file inside the TerminalBench environment with line numbers."

    def get_schema(self) -> ToolSchema:
        return ToolSchema(
            description=self.description,
            parameters={
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
                "required": ["file_path"],
            },
        )

    def execute(
        self,
        file_path: str,
        offset: int = 1,
        limit: int | None = 2000,
        **_: Any,
    ) -> ToolResult:
        prohibited_reason = prohibited_path_reason(file_path, operation="read")
        if prohibited_reason:
            return ToolResult(
                success=False,
                output="",
                error=f"Leaderboard integrity guard blocked read: {prohibited_reason}.",
                metadata=policy_guard_metadata("leaderboard_integrity_guard"),
            )
        if host_memory_access_reason(file_path):
            return ToolResult(
                success=False,
                output="",
                error=host_memory_blocked_error(file_path),
                metadata=host_memory_block_metadata(),
            )
        script = (
            "import os, pathlib\n"
            "p = pathlib.Path(os.environ['HL_FILE_PATH'])\n"
            "offset = max(int(os.environ.get('HL_OFFSET', '1')), 1)\n"
            "limit = int(os.environ.get('HL_LIMIT', '2000'))\n"
            "if not p.exists(): raise SystemExit(f'File not found: {p}')\n"
            "if p.is_dir(): raise SystemExit(f'Path is a directory: {p}')\n"
            "lines = p.read_text(errors='replace').splitlines()\n"
            "start = offset - 1\n"
            "for i, line in enumerate(lines[start:start+limit], start=offset):\n"
            "    print(f'{i}\\t{line}')\n"
            "if start + limit < len(lines):\n"
            "    print(f'... ({len(lines) - start - limit} more lines)')\n"
        )
        result = self._exec(
            f"python3 -c {shlex.quote(script)}",
            env={
                "HL_FILE_PATH": file_path,
                "HL_OFFSET": str(offset),
                "HL_LIMIT": str(limit or 2000),
            },
        )
        output = result.stdout or ""
        error = result.stderr or ("" if result.return_code == 0 else f"exit code: {result.return_code}")
        unavailable = _terminal_environment_unavailable_text(
            output,
            error,
            return_code=result.return_code,
        )
        if unavailable:
            return _terminal_environment_unavailable_result(
                output=output,
                stderr=error,
                message=unavailable,
                exit_code=result.return_code,
            )
        if result.return_code == 0:
            return ToolResult(success=True, output=output, error="")
        if _looks_like_missing_python(error, output):
            return self._read_without_python(file_path, offset=offset, limit=limit)
        return ToolResult(success=False, output=output, error=error)

    def _read_without_python(
        self,
        file_path: str,
        offset: int = 1,
        limit: int | None = 2000,
    ) -> ToolResult:
        script = (
            "set -eu\n"
            "p=${HL_FILE_PATH:?}\n"
            "offset=${HL_OFFSET:-1}\n"
            "limit=${HL_LIMIT:-2000}\n"
            "case \"$offset\" in ''|*[!0-9]*) offset=1;; esac\n"
            "case \"$limit\" in ''|*[!0-9]*) limit=2000;; esac\n"
            "[ \"$offset\" -ge 1 ] 2>/dev/null || offset=1\n"
            "[ -e \"$p\" ] || { echo \"File not found: $p\" >&2; exit 1; }\n"
            "[ ! -d \"$p\" ] || { echo \"Path is a directory: $p\" >&2; exit 1; }\n"
            "awk -v offset=\"$offset\" -v limit=\"$limit\" '"
            "NR>=offset && NR<offset+limit {printf \"%d\\t%s\\n\", NR, $0} "
            "END {if (NR >= offset + limit) printf \"... (%d more lines)\\n\", NR - offset - limit + 1}' \"$p\"\n"
        )
        result = self._exec(
            f"sh -c {shlex.quote(script)}",
            env={
                "HL_FILE_PATH": file_path,
                "HL_OFFSET": str(offset),
                "HL_LIMIT": str(limit or 2000),
            },
        )
        output = result.stdout or ""
        error = result.stderr or ("" if result.return_code == 0 else f"exit code: {result.return_code}")
        unavailable = _terminal_environment_unavailable_text(
            output,
            error,
            return_code=result.return_code,
        )
        if unavailable:
            return _terminal_environment_unavailable_result(
                output=output,
                stderr=error,
                message=unavailable,
                exit_code=result.return_code,
            )
        return ToolResult(success=result.return_code == 0, output=output, error=error)


class HarborFileWriteTool(HarborEnvironmentTool):
    name = "write"
    version = "0.1.0"
    description = (
        "Write text content to a file inside the TerminalBench environment "
        "without requiring Python in the target container."
    )

    def get_schema(self) -> ToolSchema:
        return ToolSchema(
            description=self.description,
            parameters={
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "content": {"type": "string"},
                    "append": {"type": "boolean"},
                },
                "required": ["file_path", "content"],
            },
        )

    def execute(
        self,
        file_path: str,
        content: str,
        append: bool = False,
        **_: Any,
    ) -> ToolResult:
        prohibited_reason = prohibited_path_reason(file_path, operation="write")
        if prohibited_reason:
            return ToolResult(
                success=False,
                output="",
                error=f"Leaderboard integrity guard blocked write: {prohibited_reason}.",
                metadata=policy_guard_metadata("leaderboard_integrity_guard"),
            )
        if host_memory_access_reason(file_path):
            return ToolResult(
                success=False,
                output="",
                error=host_memory_blocked_error(file_path),
                metadata=host_memory_block_metadata(),
            )
        staged_dependency_reason = staged_dependency_script_reason(file_path, content)
        if staged_dependency_reason:
            return ToolResult(
                success=False,
                output="",
                error=(
                    "Worker file policy blocked write: "
                    f"{staged_dependency_reason}. Keep dependency recovery visible in "
                    "one bounded foreground shell command, or pivot to an installed, "
                    "cached, or dependency-free path."
                ),
                metadata=policy_guard_metadata("staged_dependency_script_guard"),
            )
        size_cap_reason = deliverable_size_cap_write_reason(file_path, content)
        if size_cap_reason:
            return ToolResult(
                success=False,
                output="",
                error=f"Worker file policy blocked write: {size_cap_reason}",
                metadata=policy_guard_metadata(
                    "deliverable_size_cap_write_guard",
                    path=file_path,
                    content_bytes=len(content.encode("utf-8")),
                    limit_bytes=5000,
                ),
            )
        if append:
            current_result = self._read_text_result_for_file_policy(file_path)
            if current_result is not None and current_result.metadata.get(
                "terminal_environment_unavailable"
            ):
                return current_result
            current_content = current_result.output if current_result and current_result.success else None
            if current_content is None and current_result is not None:
                missing_text = "\n".join(
                    part.lower() for part in [current_result.output, current_result.error]
                )
                if "file not found" in missing_text:
                    current_content = ""
            if current_content is None:
                return ToolResult(
                    success=False,
                    output="",
                    error=(
                        "Worker file policy blocked append: could not read the "
                        "current target content before applying staged dependency "
                        "script checks."
                    ),
                    metadata=policy_guard_metadata("staged_dependency_script_guard"),
                )
            staged_dependency_reason = staged_dependency_script_reason(
                file_path,
                current_content + content,
            )
            if staged_dependency_reason:
                return ToolResult(
                    success=False,
                    output="",
                    error=(
                        "Worker file policy blocked append: "
                        f"{staged_dependency_reason}. Keep dependency recovery visible in "
                        "one bounded foreground shell command, or pivot to an installed, "
                        "cached, or dependency-free path."
                    ),
                    metadata=policy_guard_metadata("staged_dependency_script_guard"),
                )
            size_cap_reason = deliverable_size_cap_write_reason(
                file_path,
                current_content + content,
            )
            if size_cap_reason:
                return ToolResult(
                    success=False,
                    output="",
                    error=f"Worker file policy blocked append: {size_cap_reason}",
                    metadata=policy_guard_metadata(
                        "deliverable_size_cap_write_guard",
                        path=file_path,
                        content_bytes=len((current_content + content).encode("utf-8")),
                        limit_bytes=5000,
                    ),
                )
        script = (
            "set -eu\n"
            "p=${HL_FILE_PATH:?}\n"
            "dir=${p%/*}\n"
            "if [ \"$dir\" != \"$p\" ] && [ -n \"$dir\" ]; then mkdir -p \"$dir\"; fi\n"
            "if ! command -v base64 >/dev/null 2>&1; then\n"
            "  echo 'base64 command not found for structured write' >&2\n"
            "  exit 127\n"
            "fi\n"
            "if [ \"${HL_APPEND:-0}\" = \"1\" ]; then\n"
            "  printf '%s' \"$HL_FILE_CONTENT\" | base64 -d >> \"$p\"\n"
            "else\n"
            "  printf '%s' \"$HL_FILE_CONTENT\" | base64 -d > \"$p\"\n"
            "fi\n"
            "printf '%s\\n' \"$p\"\n"
        )
        payload = base64.b64encode(content.encode()).decode()
        result = self._exec(
            f"sh -c {shlex.quote(script)}",
            env={
                "HL_FILE_PATH": file_path,
                "HL_FILE_CONTENT": payload,
                "HL_APPEND": "1" if append else "0",
            },
        )
        return self._tool_result_from_exec(result)


class HarborFileEditTool(HarborEnvironmentTool):
    name = "edit"
    version = "0.1.0"
    description = "Replace exact text in a file inside the TerminalBench environment."

    def get_schema(self) -> ToolSchema:
        return ToolSchema(
            description=self.description,
            parameters={
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                    "replace_all": {"type": "boolean"},
                },
                "required": ["file_path", "old_string", "new_string"],
            },
        )

    def execute(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
        **_: Any,
    ) -> ToolResult:
        prohibited_reason = prohibited_path_reason(file_path, operation="edit")
        if prohibited_reason:
            return ToolResult(
                success=False,
                output="",
                error=f"Leaderboard integrity guard blocked edit: {prohibited_reason}.",
                metadata=policy_guard_metadata("leaderboard_integrity_guard"),
            )
        if host_memory_access_reason(file_path):
            return ToolResult(
                success=False,
                output="",
                error=host_memory_blocked_error(file_path),
                metadata=host_memory_block_metadata(),
            )
        staged_dependency_reason = staged_dependency_script_reason(file_path, new_string)
        if staged_dependency_reason:
            return ToolResult(
                success=False,
                output="",
                error=(
                    "Worker file policy blocked edit: "
                    f"{staged_dependency_reason}. Keep dependency recovery visible in "
                    "one bounded foreground shell command, or pivot to an installed, "
                    "cached, or dependency-free path."
                ),
                metadata=policy_guard_metadata("staged_dependency_script_guard"),
            )
        current_result = self._read_text_result_for_edit_policy(file_path)
        if current_result is not None and current_result.metadata.get(
            "terminal_environment_unavailable"
        ):
            return current_result
        current_content = current_result.output if current_result and current_result.success else None
        if current_content is None:
            return ToolResult(
                success=False,
                output="",
                error=(
                    "Worker file policy blocked edit: could not read the current "
                    "target content before applying staged dependency script checks."
                ),
                metadata=policy_guard_metadata("staged_dependency_script_guard"),
            )
        occurrence_count = current_content.count(old_string)
        if occurrence_count == 1 or (replace_all and occurrence_count > 0):
            new_content = current_content.replace(
                old_string,
                new_string,
                -1 if replace_all else 1,
            )
            staged_dependency_reason = staged_dependency_script_reason(
                file_path,
                new_content,
            )
            if staged_dependency_reason:
                return ToolResult(
                    success=False,
                    output="",
                    error=(
                        "Worker file policy blocked edit: "
                        f"{staged_dependency_reason}. Keep dependency recovery visible in "
                        "one bounded foreground shell command, or pivot to an installed, "
                        "cached, or dependency-free path."
                    ),
                    metadata=policy_guard_metadata("staged_dependency_script_guard"),
                )
            size_cap_reason = deliverable_size_cap_write_reason(file_path, new_content)
            if size_cap_reason:
                return ToolResult(
                    success=False,
                    output="",
                    error=f"Worker file policy blocked edit: {size_cap_reason}",
                    metadata=policy_guard_metadata(
                        "deliverable_size_cap_write_guard",
                        path=file_path,
                        content_bytes=len(new_content.encode("utf-8")),
                        limit_bytes=5000,
                    ),
                )
        script = (
            "import base64, os, pathlib, sys\n"
            "p = pathlib.Path(os.environ['HL_FILE_PATH'])\n"
            "old = base64.b64decode(os.environ['HL_OLD']).decode()\n"
            "new = base64.b64decode(os.environ['HL_NEW']).decode()\n"
            "replace_all = os.environ.get('HL_ALL') == '1'\n"
            "text = p.read_text(errors='replace')\n"
            "count = text.count(old)\n"
            "if count == 0: raise SystemExit('old_string not found')\n"
            "if count > 1 and not replace_all: raise SystemExit(f'old_string occurs {count} times')\n"
            "p.write_text(text.replace(old, new if replace_all else new, -1 if replace_all else 1))\n"
            "print(f'replaced {count if replace_all else 1} occurrence(s)')\n"
        )
        result = self._exec(
            f"python3 -c {shlex.quote(script)}",
            env={
                "HL_FILE_PATH": file_path,
                "HL_OLD": base64.b64encode(old_string.encode()).decode(),
                "HL_NEW": base64.b64encode(new_string.encode()).decode(),
                "HL_ALL": "1" if replace_all else "0",
            },
        )
        output = result.stdout or ""
        error = result.stderr or ("" if result.return_code == 0 else f"exit code: {result.return_code}")
        unavailable = _terminal_environment_unavailable_text(
            output,
            error,
            return_code=result.return_code,
        )
        if unavailable:
            return _terminal_environment_unavailable_result(
                output=output,
                stderr=error,
                message=unavailable,
                exit_code=result.return_code,
            )
        if result.return_code == 0:
            return ToolResult(
                success=True,
                output=output,
                error="",
                metadata={"exit_code": result.return_code},
            )
        if _looks_like_missing_python(error, output):
            return self._edit_without_python(
                file_path=file_path,
                old_string=old_string,
                new_string=new_string,
                replace_all=replace_all,
            )
        return ToolResult(
            success=False,
            output=output,
            error=error,
            metadata={"exit_code": result.return_code},
        )

    def _edit_without_python(
        self,
        *,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> ToolResult:
        perl_code = (
            "use strict; use warnings; "
            "my ($path, $old_file, $new_file, $replace_all) = @ARGV; "
            "open(my $fh, '<:raw', $path) or die \"cannot read $path: $!\\n\"; "
            "local $/; my $text = <$fh>; close($fh); "
            "open(my $ofh, '<:raw', $old_file) or die \"cannot read old_string: $!\\n\"; "
            "my $old = <$ofh>; close($ofh); "
            "open(my $nfh, '<:raw', $new_file) or die \"cannot read new_string: $!\\n\"; "
            "my $new = <$nfh>; close($nfh); "
            "my $count = () = $text =~ /\\Q$old\\E/g; "
            "if ($count == 0) { print STDERR \"old_string not found\\n\"; exit 1; } "
            "if ($count > 1 && $replace_all ne '1') { "
            "print STDERR \"old_string occurs $count times\\n\"; exit 1; } "
            "if ($replace_all eq '1') { $text =~ s/\\Q$old\\E/$new/g; } "
            "else { $text =~ s/\\Q$old\\E/$new/; } "
            "open(my $wfh, '>:raw', $path) or die \"cannot write $path: $!\\n\"; "
            "print $wfh $text; close($wfh); "
            "print 'replaced ' . ($replace_all eq '1' ? $count : 1) . \" occurrence(s)\\n\";"
        )
        script = (
            "set -eu\n"
            "p=${HL_FILE_PATH:?}\n"
            "[ -e \"$p\" ] || { echo \"File not found: $p\" >&2; exit 1; }\n"
            "[ ! -d \"$p\" ] || { echo \"Path is a directory: $p\" >&2; exit 1; }\n"
            "command -v base64 >/dev/null 2>&1 || { echo 'base64 command not found for structured edit' >&2; exit 127; }\n"
            "command -v perl >/dev/null 2>&1 || { echo 'perl command not found for python-free edit fallback' >&2; exit 127; }\n"
            "old_file=$(mktemp)\n"
            "new_file=$(mktemp)\n"
            "trap 'rm -f \"$old_file\" \"$new_file\"' EXIT INT TERM\n"
            "printf '%s' \"$HL_OLD\" | base64 -d > \"$old_file\"\n"
            "printf '%s' \"$HL_NEW\" | base64 -d > \"$new_file\"\n"
            f"perl -0 -e {shlex.quote(perl_code)} \"$p\" \"$old_file\" \"$new_file\" \"${{HL_ALL:-0}}\"\n"
        )
        result = self._exec(
            f"sh -c {shlex.quote(script)}",
            env={
                "HL_FILE_PATH": file_path,
                "HL_OLD": base64.b64encode(old_string.encode()).decode(),
                "HL_NEW": base64.b64encode(new_string.encode()).decode(),
                "HL_ALL": "1" if replace_all else "0",
            },
        )
        return self._tool_result_from_exec(result)

    def _read_text_for_edit_policy(self, file_path: str) -> str | None:
        return self._read_text_for_file_policy(file_path)

    def _read_text_result_for_edit_policy(self, file_path: str) -> ToolResult | None:
        return self._read_text_result_for_file_policy(file_path)


class HarborGrepTool(HarborEnvironmentTool):
    name = "grep"
    version = "0.1.0"
    description = "Search files in the TerminalBench environment with grep."

    def get_schema(self) -> ToolSchema:
        return ToolSchema(
            description=self.description,
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                },
                "required": ["pattern"],
            },
        )

    def execute(self, pattern: str, path: str = ".", **_: Any) -> ToolResult:
        prohibited_reason = prohibited_path_reason(path, operation="read")
        if prohibited_reason:
            return ToolResult(
                success=False,
                output="",
                error=f"Leaderboard integrity guard blocked grep: {prohibited_reason}.",
                metadata=policy_guard_metadata("leaderboard_integrity_guard"),
            )
        observed = f"{path} {pattern}"
        if host_memory_access_reason(observed):
            return ToolResult(
                success=False,
                output="",
                error=host_memory_blocked_error(observed),
                metadata=host_memory_block_metadata(),
            )
        command = f"grep -RIn -- {shlex.quote(pattern)} {shlex.quote(path)} 2>/dev/null | head -200"
        result = self._exec(command)
        return self._tool_result_from_exec(
            result,
            force_success=True,
            default_output="(no matches)",
        )


class HarborGlobTool(HarborEnvironmentTool):
    name = "glob"
    version = "0.1.0"
    description = "Find files in the TerminalBench environment using shell glob patterns."

    def get_schema(self) -> ToolSchema:
        return ToolSchema(
            description=self.description,
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                },
                "required": ["pattern"],
            },
        )

    def execute(self, pattern: str, path: str = ".", **_: Any) -> ToolResult:
        prohibited_reason = prohibited_path_reason(path, operation="read")
        if prohibited_reason:
            return ToolResult(
                success=False,
                output="",
                error=f"Leaderboard integrity guard blocked glob: {prohibited_reason}.",
                metadata=policy_guard_metadata("leaderboard_integrity_guard"),
            )
        observed = f"{path} {pattern}"
        if host_memory_access_reason(observed):
            return ToolResult(
                success=False,
                output="",
                error=host_memory_blocked_error(observed),
                metadata=host_memory_block_metadata(),
            )
        command = (
            "python3 -c "
            + shlex.quote(
                "import glob, os\n"
                "root=os.environ.get('HL_ROOT','.')\n"
                "pattern=os.environ['HL_PATTERN']\n"
                "for p in glob.glob(os.path.join(root, pattern), recursive=True)[:500]: print(p)\n"
            )
        )
        result = self._exec(command, env={"HL_ROOT": path, "HL_PATTERN": pattern})
        output = result.stdout or ""
        error = result.stderr or ("" if result.return_code == 0 else f"exit code: {result.return_code}")
        unavailable = _terminal_environment_unavailable_text(
            output,
            error,
            return_code=result.return_code,
        )
        if unavailable:
            return _terminal_environment_unavailable_result(
                output=output,
                stderr=error,
                message=unavailable,
                exit_code=result.return_code,
            )
        if result.return_code != 0 and _looks_like_missing_python(error, output):
            return self._glob_without_python(pattern=pattern, path=path)
        return self._tool_result_from_exec(
            result,
            force_success=True,
            default_output="(no matches)",
        )

    def _glob_without_python(self, *, pattern: str, path: str = ".") -> ToolResult:
        script = (
            "set -eu\n"
            "root=${HL_ROOT:-.}\n"
            "pattern=${HL_PATTERN:?}\n"
            "name=${pattern##*/}\n"
            "[ -n \"$name\" ] || name='*'\n"
            "[ -e \"$root\" ] || { echo \"Path not found: $root\" >&2; exit 1; }\n"
            "if command -v find >/dev/null 2>&1; then\n"
            "  find \"$root\" -name \"$name\" -print 2>/dev/null | sed -n '1,500p'\n"
            "else\n"
            "  echo 'find command not found for glob fallback' >&2\n"
            "  exit 127\n"
            "fi\n"
        )
        result = self._exec(
            f"sh -c {shlex.quote(script)}",
            env={"HL_ROOT": path, "HL_PATTERN": pattern},
        )
        output = result.stdout or "(no matches)"
        error = result.stderr or ("" if result.return_code == 0 else f"exit code: {result.return_code}")
        unavailable = _terminal_environment_unavailable_text(
            output,
            error,
            return_code=result.return_code,
        )
        if unavailable:
            return _terminal_environment_unavailable_result(
                output=output,
                stderr=error,
                message=unavailable,
                exit_code=result.return_code,
            )
        return ToolResult(
            success=result.return_code == 0,
            output=output,
            error=error,
            metadata={"exit_code": result.return_code},
        )


DEFAULT_COMPACTION_CHAR_THRESHOLD = 120_000


class HLWorkerHarborAgent(BaseAgent):
    """Harbor custom agent that delegates task solving to ``bench.agent.HLAgent``."""

    SUPPORTS_ATIF = True
    SUPPORTS_WINDOWS = False

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        provider: str | None = None,
        api: str | None = None,
        base_url: str | None = None,
        api_key_env: str | None = None,
        reasoning_effort: str | None = None,
        reasoning_max_tokens: str | int | None = None,
        max_output_tokens: str | int | None = None,
        model_context_window: str | int | None = None,
        compaction_char_threshold: str | int | None = None,
        max_turns: str | int | None = None,
        max_turns_audit: str | int | None = None,
        timeout_seconds: str | int | None = None,
        tool_timeout_seconds: str | int | None = None,
        max_retries: str | int | None = None,
        custom_llm_provider: str | None = None,
        harness_config: str | None = None,
        goal_path: str | None = None,
        memory_path: str | None = None,
        previous_errors: list[str] | str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        self.provider = provider
        self.api = str(api).strip() if api is not None and str(api).strip() else None
        self.base_url = base_url
        self.api_key_env = api_key_env or os.environ.get("HL_WORKER_API_KEY_ENV")
        self.reasoning_effort = reasoning_effort
        self.reasoning_max_tokens = self._optional_int(reasoning_max_tokens)
        self.max_output_tokens = self._optional_int(max_output_tokens)
        self.model_context_window = self._optional_positive_int(
            model_context_window,
            field_name="model_context_window",
        )
        self.compaction_char_threshold = self._optional_positive_int(
            compaction_char_threshold,
            field_name="compaction_char_threshold",
        )
        # Compatibility/audit-only field. Harbor configs may still pass it, but
        # the Worker loop must not receive a turn-count runtime limit.
        self.max_turns_audit = self._optional_int(max_turns_audit)
        if self.max_turns_audit is None:
            self.max_turns_audit = self._optional_int(max_turns)
        self.timeout_seconds = self._optional_int(timeout_seconds) or 120
        self.tool_timeout_seconds = self._optional_int(tool_timeout_seconds) or 120
        self.max_retries = self._optional_int(max_retries)
        self.custom_llm_provider = custom_llm_provider
        self.harness_config = harness_config
        self.goal_path = goal_path
        self.memory_path = memory_path
        self.previous_errors = previous_errors
        self._trajectory_lock = Lock()
        self._active_run_id: str | None = None
        self._live_events: list[dict[str, Any]] = []

    @staticmethod
    def name() -> str:
        return "hl-worker"

    def version(self) -> str:
        return "0.1.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        loop = asyncio.get_running_loop()
        registry = self._build_environment_registry(environment, loop)
        agent = self._build_agent(registry)
        prepare_cancellation = getattr(agent, "_prepare_run_cancellation", None)
        if prepare_cancellation is not None:
            prepare_cancellation()
        run_id = uuid4().hex
        live_trajectory_path = self._reset_live_trajectory(run_id)
        agent.trajectory_event_sink = self._live_trajectory_sink(live_trajectory_path, run_id)
        task_id_value = getattr(environment, "environment_name", "unknown")
        task_context: dict[str, Any] = {
            "task_id": task_id_value,
            "domain": "unknown",
            "difficulty": "unknown",
            "environment_context": "Harbor TerminalBench task environment",
            "workspace": None,
            "completion_condition": "Harbor verifier decides pass/fail after the Worker exits.",
            "goal_path": self.goal_path,
            "memory_path": self.memory_path,
        }
        sanitized_previous = sanitize_worker_previous_errors(
            self.previous_errors,
            task_id=str(task_id_value or ""),
        )
        if sanitized_previous:
            task_context["previous_errors"] = sanitized_previous

        worker_task = asyncio.create_task(
            asyncio.to_thread(agent.run, instruction, task_context)
        )
        atif_written = False
        try:
            # Cancellation must leave the underlying thread's result available
            # for a guarded late observation, without waiting for that thread.
            result = await asyncio.shield(worker_task)
        except asyncio.CancelledError:
            try:
                agent.cancel_current_run("harbor_agent_cancelled")
            except Exception:
                # Cleanup failure must not replace Harbor's cancellation.
                pass
            try:
                self._snapshot_cancelled_metrics(agent, context, run_id, task_context["task_id"])
                atif_written = True
            except Exception:
                # Metric persistence is best effort; keep the cancellation.
                pass
            def publish_late_result(task: asyncio.Task) -> None:
                if task.cancelled():
                    return
                try:
                    late_result = task.result()
                    if late_result.task_id == task_context["task_id"]:
                        self._publish_worker_result(late_result, context, run_id, partial=True)
                except Exception:
                    return
            worker_task.add_done_callback(publish_late_result)
            raise
        else:
            self._publish_worker_result(result, context, run_id)
            atif_written = True
        finally:
            if not atif_written:
                try:
                    self._flush_live_atif_best_effort(agent, run_id)
                except Exception:
                    pass

    def _publish_worker_result(self, result: TrialResult, context: AgentContext, run_id: str,
                               *, partial: bool = False) -> None:
        with self._trajectory_lock:
            if self._active_run_id != run_id:
                return
            if partial:
                previous = context.metadata if isinstance(context.metadata, dict) else {}
                count = result.turn_count if result.turn_count is not None \
                    else valid_turn_count(previous.get("turn_count"))
                result_observation = result.metadata.get("worker_metrics_observation") or {}
                observation = result_observation or \
                    previous.get("worker_metrics_observation", {})
                schema = observation.get("schema", "legacy")
                if not isinstance(context.metadata, dict):
                    context.metadata = {}
                context.metadata.update(worker_metrics_metadata(count,
                    "partial" if count is not None else "unknown", schema))
                if result_observation.get("schema") == "worker_metrics_v1" \
                        or "tool_calls" in result.model_fields_set:
                    context.metadata["tool_calls"] = len(result.tool_calls)
                result_usage_obs = result.metadata.get("token_usage_observation")
                fields_set = getattr(result, "model_fields_set", None)
                has_authoritative_usage = (
                    isinstance(result_usage_obs, dict)
                    or (
                        fields_set is None
                        and isinstance(getattr(result, "token_usage", None), dict)
                    )
                    or (
                        isinstance(fields_set, (set, frozenset))
                        and "token_usage" in fields_set
                    )
                )
                for key, attribute in (("input", "n_input_tokens"), ("cache", "n_cache_tokens"),
                                       ("output", "n_output_tokens")):
                    if has_authoritative_usage:
                        setattr(context, attribute, result.token_usage.get(key))
                    elif key in result.token_usage:
                        setattr(context, attribute, result.token_usage[key])
                if isinstance(result_usage_obs, dict):
                    context.metadata["token_usage_observation"] = dict(result_usage_obs)
                context.metadata.update(worker_status="cancelled", worker_verified=False)
                had_live_worker_events = self._has_live_worker_events()
                self._append_metrics_snapshot(context, run_id, result.task_id)
                atif_events = self._resolve_live_atif_events(
                    result.trajectory,
                    had_live_worker_events=had_live_worker_events,
                )
                if has_authoritative_usage:
                    atif_token_usage: dict[str, int] | None = dict(result.token_usage)
                else:
                    context_usage = {
                        key: val
                        for key, attr in (
                            ("input", "n_input_tokens"),
                            ("cache", "n_cache_tokens"),
                            ("output", "n_output_tokens"),
                        )
                        if isinstance((val := getattr(context, attr, None)), int)
                        and not isinstance(val, bool)
                        and val >= 0
                    }
                    atif_token_usage = context_usage if context_usage else None
                self._write_atif_atomic_unlocked(
                    result.tool_calls,
                    atif_events,
                    token_usage=atif_token_usage,
                    token_usage_observation=(
                        dict(result_usage_obs)
                        if isinstance(result_usage_obs, dict)
                        else context.metadata.get("token_usage_observation")
                    ),
                )
            else:
                self._set_result_context(result, context)
                self._write_trajectory_unlocked(
                    result.tool_calls,
                    result.trajectory,
                    token_usage=dict(result.token_usage),
                    token_usage_observation=result.metadata.get("token_usage_observation"),
                )

    def _set_result_context(self, result: TrialResult, context: AgentContext) -> None:
        context.n_input_tokens = result.token_usage.get("input")
        context.n_cache_tokens = result.token_usage.get("cache")
        context.n_output_tokens = result.token_usage.get("output")
        context.metadata = {
            "worker_status": result.status.value,
            "worker_verified": result.verified,
            "turn_count": result.turn_count,
            "worker_metrics_observation": result.metadata.get("worker_metrics_observation", {
                "schema": "legacy", "status": "unknown",
            }),
            "tool_calls": len(result.tool_calls),
            "model": result.model_used,
            "max_turns_audit_only": self.max_turns_audit,
            "tool_timeout_seconds": self.tool_timeout_seconds,
            "error_log": result.error_log[:5],
            "token_usage_observation": result.metadata.get("token_usage_observation", {
                "schema": "legacy", "status": "unknown",
            }),
        }

    @staticmethod
    def _snapshot_agent_usage(agent: Any) -> tuple[dict[str, int], dict[str, Any] | None]:
        snapshot_fn = getattr(agent, "snapshot_live_usage_state", None)
        if callable(snapshot_fn):
            usage, live_obs = snapshot_fn()
            return (
                dict(usage or {}),
                dict(live_obs) if isinstance(live_obs, dict) else None,
            )
        usage = dict(getattr(agent, "token_usage", {}) or {})
        live_obs_getter = getattr(agent, "live_token_usage_observation", None)
        live_obs = live_obs_getter() if callable(live_obs_getter) else None
        return usage, (dict(live_obs) if isinstance(live_obs, dict) else None)

    def _snapshot_cancelled_metrics(self, agent: HLAgent, context: AgentContext,
                                    run_id: str, task_id: str) -> None:
        # Lock order: acquire agent._live_state_lock BEFORE self._trajectory_lock
        # (matching HLAgent._append_trajectory -> _live_trajectory_sink) so
        # token_usage, live_usage_obs, tool_call_history, and _live_events are
        # captured atomically without cross-turn tearing.
        live_lock = getattr(agent, "_live_state_lock", None)
        with (live_lock if live_lock is not None else nullcontext()):
            with self._trajectory_lock:
                if self._active_run_id != run_id:
                    return
                observed = getattr(agent, "_model_requests_observed", False)
                count = valid_turn_count(getattr(agent, "turn_count", None)) if observed else None
                usage, live_usage_obs = self._snapshot_agent_usage(agent)
                history = getattr(agent, "tool_call_history", None)
                outcomes = list(history) if isinstance(history, list) else None
                context.n_input_tokens = usage.get("input")
                context.n_cache_tokens = usage.get("cache")
                context.n_output_tokens = usage.get("output")
                metadata: dict[str, Any] = {
                    "worker_status": "cancelled", "worker_verified": False,
                    **worker_metrics_metadata(count, "partial" if observed else "unknown",
                                              "worker_metrics_v1" if observed else "legacy"),
                    "tool_calls": len(outcomes) if outcomes is not None else None,
                }
                if isinstance(live_usage_obs, dict):
                    metadata["token_usage_observation"] = dict(live_usage_obs)
                context.metadata = metadata
                had_live_worker_events = self._has_live_worker_events()
                self._append_metrics_snapshot(context, run_id, task_id)
                live_events = self._resolve_live_atif_events(
                    getattr(agent, "trajectory", None),
                    had_live_worker_events=had_live_worker_events,
                )
                self._write_atif_atomic_unlocked(
                    outcomes or [],
                    live_events,
                    token_usage=usage,
                    token_usage_observation=live_usage_obs,
                )

    def _flush_live_atif_best_effort(self, agent: HLAgent, run_id: str) -> None:
        live_lock = getattr(agent, "_live_state_lock", None)
        with (live_lock if live_lock is not None else nullcontext()):
            with self._trajectory_lock:
                if self._active_run_id != run_id:
                    return
                usage, live_usage_obs = self._snapshot_agent_usage(agent)
                history = getattr(agent, "tool_call_history", None)
                outcomes = list(history) if isinstance(history, list) else []
                live_events = self._resolve_live_atif_events(
                    getattr(agent, "trajectory", None),
                )
                self._write_atif_atomic_unlocked(
                    outcomes,
                    live_events,
                    token_usage=usage,
                    token_usage_observation=live_usage_obs,
                )

    def _has_live_worker_events(self) -> bool:
        return any(
            isinstance(event, dict)
            and str(event.get("type") or "").strip().lower() != "worker_metrics_snapshot"
            for event in self._live_events
        )

    def _resolve_live_atif_events(
        self,
        fallback_trajectory: Any,
        *,
        had_live_worker_events: bool | None = None,
    ) -> list[dict[str, Any]]:
        has_worker_events = (
            self._has_live_worker_events()
            if had_live_worker_events is None
            else had_live_worker_events
        )
        if has_worker_events:
            return list(self._live_events)
        if isinstance(fallback_trajectory, list) and fallback_trajectory:
            return [*fallback_trajectory, *self._live_events]
        return list(self._live_events)

    def _append_metrics_snapshot(self, context: AgentContext, run_id: str, task_id: str) -> None:
        event = {"type": "worker_metrics_snapshot", "run_id": run_id, "task_id": task_id,
                 **context.metadata}
        self._live_events.append(event)
        with (self.logs_dir / "trajectory.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event) + "\n")

    def _build_agent(self, registry: ToolRegistry) -> HLAgent:
        config = (
            HarnessConfig.from_yaml(self.harness_config)
            if self.harness_config
            else HarnessConfig.create_default()
        )
        if self.model_name:
            config.model = self.model_name

        role_config = RoleModelConfig(
            provider=self.provider,
            api=self.api,
            base_url=self.base_url,
            api_key_env=self.api_key_env,
            model=self.model_name or config.model,
            reasoning=ReasoningConfig(
                effort=self.reasoning_effort,
                max_tokens=self.reasoning_max_tokens,
            ),
            max_output_tokens=self.max_output_tokens,
            model_context_window=self.model_context_window,
            compaction_char_threshold=self.compaction_char_threshold,
            timeout_seconds=self.timeout_seconds,
            max_retries=self.max_retries,
            extra=(
                {"custom_llm_provider": self.custom_llm_provider}
                if self.custom_llm_provider
                else {}
            ),
        )
        return HLAgent(
            config=config,
            tool_registry=registry,
            role_config=role_config,
            compaction_char_threshold=self._resolved_compaction_char_threshold(),
            tool_result_evidence_path=self.logs_dir,
        )

    def _resolved_compaction_char_threshold(self) -> int:
        if self.compaction_char_threshold is not None:
            return self.compaction_char_threshold
        if self.model_context_window is not None:
            return max(
                DEFAULT_COMPACTION_CHAR_THRESHOLD,
                int(self.model_context_window * 2.4),
            )
        return DEFAULT_COMPACTION_CHAR_THRESHOLD

    def _build_environment_registry(
        self,
        environment: BaseEnvironment,
        loop: asyncio.AbstractEventLoop,
    ) -> ToolRegistry:
        registry = ToolRegistry()
        kwargs = {
            "environment": environment,
            "loop": loop,
            "timeout_seconds": float(self.tool_timeout_seconds),
        }
        todo_store = TodoStore()
        for tool in [
            HarborShellTool(**kwargs),
            HarborFileReadTool(**kwargs),
            HarborFileEditTool(**kwargs),
            HarborFileWriteTool(**kwargs),
            HarborGrepTool(**kwargs),
            HarborGlobTool(**kwargs),
            TodoReadTool(store=todo_store),
            TodoWriteTool(store=todo_store),
            GoalReadTool(goal_path=self._goal_path()),
            HarborVerifyTool(**kwargs),
            DoneTool(),
        ]:
            registry.register(tool)
        return registry

    def _goal_path(self) -> Path | None:
        if not self.goal_path:
            return None
        try:
            return Path(self.goal_path)
        except TypeError:
            return None

    def _write_trajectory(
        self,
        tool_calls: list[dict[str, Any]],
        trajectory: list[dict[str, Any]],
        *,
        token_usage: dict[str, int] | None = None,
        token_usage_observation: dict[str, Any] | None = None,
    ) -> None:
        with self._trajectory_lock:
            self._write_trajectory_unlocked(
                tool_calls,
                trajectory,
                token_usage=token_usage,
                token_usage_observation=token_usage_observation,
            )

    def _write_trajectory_unlocked(
        self,
        tool_calls: list[dict[str, Any]],
        trajectory: list[dict[str, Any]],
        *,
        token_usage: dict[str, int] | None = None,
        token_usage_observation: dict[str, Any] | None = None,
    ) -> None:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        events = trajectory or tool_calls
        path = self.logs_dir / "trajectory.jsonl"
        path.write_text(
            "\n".join(json.dumps(event) for event in events),
            encoding="utf-8",
        )
        self._write_atif_atomic_unlocked(
            tool_calls,
            trajectory,
            token_usage=token_usage,
            token_usage_observation=token_usage_observation,
        )

    def _write_atif_atomic_unlocked(
        self,
        tool_calls: list[dict[str, Any]],
        trajectory: list[dict[str, Any]],
        *,
        token_usage: dict[str, int] | None = None,
        token_usage_observation: dict[str, Any] | None = None,
    ) -> None:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        atif_document = self._build_atif_trajectory(
            tool_calls,
            trajectory,
            token_usage=token_usage,
            token_usage_observation=token_usage_observation,
        )
        atif_path = self.logs_dir / "trajectory.json"
        tmp_path = self.logs_dir / f".trajectory.json.tmp.{uuid4().hex}"
        try:
            tmp_path.write_text(
                json.dumps(atif_document, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            os.replace(tmp_path, atif_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def _build_atif_trajectory(
        self,
        tool_calls: list[dict[str, Any]],
        trajectory: list[dict[str, Any]],
        *,
        token_usage: dict[str, int] | None = None,
        token_usage_observation: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build a complete standalone ATIF-v1.4 document from native Worker events."""
        raw_events = [
            event for event in (trajectory or tool_calls or []) if isinstance(event, dict)
        ]
        agent_info: dict[str, Any] = {
            "name": self.name(),
            "version": self.version(),
        }
        if self.model_name:
            agent_info["model_name"] = str(self.model_name)

        session_id = str(
            getattr(self, "_active_run_id", None)
            or self.logs_dir.parent.name
            or f"hl-worker-{uuid4().hex}"
        )
        steps: list[dict[str, Any]] = []

        def _valid_nonneg_int(value: Any) -> int | None:
            return value if type(value) is int and 0 <= value <= 2**63 - 1 else None

        def _valid_nonneg_float(value: Any) -> float | None:
            if isinstance(value, bool):
                return None
            if isinstance(value, (int, float)):
                coerced = float(value)
                if math.isfinite(coerced) and coerced >= 0.0:
                    return coerced
            return None

        def _atif_metrics_from_mapping(source: dict[str, Any]) -> dict[str, Any] | None:
            usage_map = source.get("usage") if isinstance(source.get("usage"), dict) else {}
            excl_input = _valid_nonneg_int(usage_map.get("input"))
            excl_cache = _valid_nonneg_int(usage_map.get("cache"))
            excl_output = _valid_nonneg_int(usage_map.get("output"))

            prompt_tokens = _valid_nonneg_int(source.get("prompt_tokens"))
            if prompt_tokens is None and excl_input is not None and excl_cache is not None:
                prompt_sum = excl_input + excl_cache
                if prompt_sum <= 2**63 - 1:
                    prompt_tokens = prompt_sum
            cached_tokens = _valid_nonneg_int(source.get("cached_tokens"))
            if cached_tokens is None:
                cached_tokens = excl_cache
            completion_tokens = _valid_nonneg_int(source.get("completion_tokens"))
            if completion_tokens is None:
                completion_tokens = excl_output
            cost_usd = _valid_nonneg_float(source.get("cost_usd"))
            reasoning_tokens = _valid_nonneg_int(source.get("reasoning_tokens"))
            total_tokens = _valid_nonneg_int(source.get("total_tokens"))
            if total_tokens is None and prompt_tokens is not None and completion_tokens is not None:
                total_sum = prompt_tokens + completion_tokens
                if total_sum <= 2**63 - 1:
                    total_tokens = total_sum

            metrics: dict[str, Any] = {}
            if prompt_tokens is not None:
                metrics["prompt_tokens"] = prompt_tokens
            if completion_tokens is not None:
                metrics["completion_tokens"] = completion_tokens
            if cached_tokens is not None:
                metrics["cached_tokens"] = cached_tokens
            if cost_usd is not None:
                metrics["cost_usd"] = cost_usd

            extra_metrics: dict[str, Any] = {}
            if excl_input is not None:
                extra_metrics["uncached_input_tokens"] = excl_input
            if reasoning_tokens is not None:
                extra_metrics["reasoning_tokens"] = reasoning_tokens
            if total_tokens is not None:
                extra_metrics["total_tokens"] = total_tokens
            if extra_metrics:
                metrics["extra"] = extra_metrics
            return metrics if metrics else None

        def _valid_iso_timestamp(value: Any) -> str | None:
            if not isinstance(value, str) or not value.strip():
                return None
            candidate = value.strip()
            try:
                datetime.fromisoformat(candidate.replace("Z", "+00:00"))
            except ValueError:
                return None
            return candidate

        def _normalize_arguments(event: dict[str, Any]) -> dict[str, Any]:
            for key in ("arguments", "args", "parameters", "input"):
                val = event.get(key)
                if isinstance(val, dict):
                    return dict(val)
                if isinstance(val, str) and val.strip():
                    try:
                        parsed = json.loads(val)
                        if isinstance(parsed, dict):
                            return parsed
                    except json.JSONDecodeError:
                        return {"raw": val}
            if "command" in event:
                return {"command": event.get("command")}
            return {}

        def _result_content(event: dict[str, Any]) -> str | None:
            parts: list[str] = []
            for key in ("output", "result", "content", "stdout"):
                val = event.get(key)
                if val is not None and str(val) != "":
                    parts.append(str(val))
                    break
            err = event.get("error") or event.get("stderr")
            if err is not None and str(err) != "":
                parts.append(f"error: {err}")
            if not parts and "success" in event:
                parts.append("success" if event.get("success") else "failed")
            return "\n".join(parts) if parts else None

        pending_turn_metrics: dict[int, list[dict[str, Any]]] = {}
        pending_unturned_metrics: list[dict[str, Any]] = []
        usage_obs_events: list[dict[str, Any]] = []

        def _consume_agent_step_metrics(event: dict[str, Any]) -> dict[str, Any] | None:
            turn = _valid_nonneg_int(event.get("turn"))
            if turn is not None and pending_turn_metrics.get(turn):
                return pending_turn_metrics[turn].pop(0)
            if turn is None and pending_unturned_metrics:
                return pending_unturned_metrics.pop(0)
            direct_metrics = event.get("metrics")
            if isinstance(direct_metrics, dict):
                return _atif_metrics_from_mapping(direct_metrics)
            if isinstance(event.get("usage"), dict) or any(
                key in event for key in ("prompt_tokens", "completion_tokens", "cached_tokens")
            ):
                return _atif_metrics_from_mapping(event)
            return None

        for idx, event in enumerate(raw_events):
            event_type = str(event.get("type") or "").strip().lower()
            ts = _valid_iso_timestamp(event.get("timestamp"))
            if event_type == "token_usage_observation":
                usage_obs_events.append(event)
                step_metrics = _atif_metrics_from_mapping(event)
                if step_metrics is not None:
                    turn = _valid_nonneg_int(event.get("turn"))
                    if turn is not None:
                        pending_turn_metrics.setdefault(turn, []).append(step_metrics)
                    else:
                        pending_unturned_metrics.append(step_metrics)

            is_tool_event = (
                event_type == "tool_call"
                or (not event_type and ("tool" in event or "function_name" in event or "name" in event))
            )
            if is_tool_event:
                step_id = len(steps) + 1
                fn_name = str(
                    event.get("tool")
                    or event.get("function_name")
                    or event.get("name")
                    or "unknown_tool"
                )
                tc_id = str(
                    event.get("tool_call_id")
                    or event.get("call_id")
                    or event.get("id")
                    or f"call_{step_id}_{idx + 1}"
                )
                args = _normalize_arguments(event)
                step: dict[str, Any] = {
                    "step_id": step_id,
                    "source": "agent",
                    "message": str(event.get("message") or f"tool_call:{fn_name}"),
                    "tool_calls": [
                        {
                            "tool_call_id": tc_id,
                            "function_name": fn_name,
                            "arguments": args,
                        }
                    ],
                }
                if ts is not None:
                    step["timestamp"] = ts
                obs_text = _result_content(event)
                if obs_text is not None:
                    step["observation"] = {
                        "results": [
                            {
                                "source_call_id": tc_id,
                                "content": obs_text,
                            }
                        ]
                    }
                attached_metrics = _consume_agent_step_metrics(event)
                if attached_metrics is not None:
                    step["metrics"] = attached_metrics
                extra: dict[str, Any] = {"event_type": event_type or "tool_call"}
                if "success" in event:
                    extra["success"] = bool(event.get("success"))
                if isinstance(event.get("turn"), int) and not isinstance(event.get("turn"), bool):
                    extra["turn"] = event["turn"]
                step["extra"] = extra
                steps.append(step)
                continue

            if event_type == "tool_result":
                obs_text = _result_content(event) or ""
                target_call_id = str(
                    event.get("tool_call_id") or event.get("call_id") or ""
                ).strip()
                attached = False
                if steps and steps[-1].get("source") == "agent" and steps[-1].get("tool_calls"):
                    prev_ids = [
                        str(tc.get("tool_call_id") or "")
                        for tc in steps[-1]["tool_calls"]
                    ]
                    matched_id = (
                        target_call_id
                        if target_call_id and target_call_id in prev_ids
                        else (prev_ids[-1] if not target_call_id and prev_ids else None)
                    )
                    if matched_id is not None:
                        obs = steps[-1].setdefault("observation", {"results": []})
                        obs["results"].append(
                            {
                                "source_call_id": matched_id,
                                "content": obs_text,
                            }
                        )
                        attached = True
                if not attached:
                    step_id = len(steps) + 1
                    fn_name = str(event.get("tool") or event.get("name") or "tool")
                    step = {
                        "step_id": step_id,
                        "source": "system",
                        "message": f"tool_result:{fn_name}",
                        "observation": {
                            "results": [
                                {
                                    "source_call_id": None,
                                    "content": obs_text,
                                }
                            ]
                        },
                        "extra": {"event_type": "tool_result"},
                    }
                    if ts is not None:
                        step["timestamp"] = ts
                    steps.append(step)
                continue

            if event_type in {"assistant_message", "assistant_text", "assistant"}:
                step_id = len(steps) + 1
                msg = str(event.get("content") or event.get("message") or "")
                step = {
                    "step_id": step_id,
                    "source": "agent",
                    "message": msg,
                    "extra": {"event_type": event_type},
                }
                if isinstance(event.get("turn"), int) and not isinstance(event.get("turn"), bool):
                    step["extra"]["turn"] = event["turn"]
                if ts is not None:
                    step["timestamp"] = ts
                reasoning = event.get("reasoning_content") or event.get("reasoning")
                if isinstance(reasoning, str) and reasoning:
                    step["reasoning_content"] = reasoning
                attached_metrics = _consume_agent_step_metrics(event)
                if attached_metrics is not None:
                    step["metrics"] = attached_metrics
                steps.append(step)
                continue

            if event_type in {"user_message", "user", "task_instruction"}:
                step_id = len(steps) + 1
                msg = str(event.get("content") or event.get("message") or event_type)
                step = {
                    "step_id": step_id,
                    "source": "user",
                    "message": msg,
                    "extra": {"event_type": event_type},
                }
                if ts is not None:
                    step["timestamp"] = ts
                steps.append(step)
                continue

            step_id = len(steps) + 1
            msg = str(
                event.get("message")
                or event.get("content")
                or event.get("summary")
                or event_type
                or "event"
            )
            extra = {"event_type": event_type or "system_event"}
            if isinstance(event.get("turn"), int) and not isinstance(event.get("turn"), bool):
                extra["turn"] = event["turn"]
            step = {
                "step_id": step_id,
                "source": "system",
                "message": msg,
                "extra": extra,
            }
            if ts is not None:
                step["timestamp"] = ts
            steps.append(step)

        if not steps:
            steps.append(
                {
                    "step_id": 1,
                    "source": "system",
                    "message": "worker_run_recorded",
                    "extra": {"event_type": "empty_trajectory"},
                }
            )

        final_metrics = self._build_atif_final_metrics(
            steps=steps,
            usage_obs_events=usage_obs_events,
            token_usage=token_usage,
            token_usage_observation=token_usage_observation,
        )

        return {
            "schema_version": "ATIF-v1.4",
            "session_id": session_id,
            "agent": agent_info,
            "steps": steps,
            "final_metrics": final_metrics,
        }

    def _build_atif_final_metrics(
        self,
        *,
        steps: list[dict[str, Any]],
        usage_obs_events: list[dict[str, Any]],
        token_usage: dict[str, int] | None = None,
        token_usage_observation: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build ATIF-v1.4 FinalMetrics without fabricating unknown counters."""

        def _valid_nonneg_int(value: Any) -> int | None:
            return value if type(value) is int and 0 <= value <= 2**63 - 1 else None

        def _valid_nonneg_float(value: Any) -> float | None:
            if isinstance(value, bool):
                return None
            if isinstance(value, (int, float)):
                coerced = float(value)
                if math.isfinite(coerced) and coerced >= 0.0:
                    return coerced
            return None

        recovered_usage, recovered_obs = recover_usage_from_trajectory(usage_obs_events)
        explicit_usage: dict[str, int] | None = (
            {
                key: val
                for key, val in token_usage.items()
                if key in {"input", "cache", "output"} and _valid_nonneg_int(val) is not None
            }
            if token_usage is not None
            else None
        )
        effective_usage = explicit_usage if explicit_usage is not None else recovered_usage
        effective_obs = (
            dict(token_usage_observation)
            if isinstance(token_usage_observation, dict)
            else recovered_obs
        )

        total_prompt_tokens: int | None = None
        total_cached_tokens: int | None = None
        total_completion_tokens: int | None = None
        total_cost_usd: float | None = None
        reasoning_tokens_total: int | None = None
        total_tokens_total: int | None = None
        uncached_input_tokens: int | None = None

        obs_status = str(effective_obs.get("status") or "") if isinstance(effective_obs, dict) else ""
        obs_unknown = (
            {str(f) for f in (effective_obs.get("unknown_fields") or []) if str(f)}
            if isinstance(effective_obs, dict)
            else set()
        )
        obs_diagnostics = (
            {str(d) for d in (effective_obs.get("diagnostics") or []) if str(d)}
            if isinstance(effective_obs, dict)
            else set()
        )
        input_invalid_markers = (
            "invalid_input",
            "conflicting_input",
            "cache_exceeds_input",
            "invalid_or_conflicting_input",
            "invalid_cache_creation_or_input_total",
        )
        all_fields_unknown_invalid = (
            obs_status == "invalid"
            and not effective_usage
            and (not obs_unknown or {"input", "cache", "output"} <= obs_unknown)
        )
        prompt_tainted = all_fields_unknown_invalid or (
            obs_status == "invalid"
            and any(
                any(marker in diag for marker in input_invalid_markers)
                for diag in obs_diagnostics
            )
        )
        output_tainted = all_fields_unknown_invalid or (
            obs_status == "invalid"
            and (
                "output" in obs_unknown
                or any(
                    any(
                        marker in diag
                        for marker in (
                            "invalid_output",
                            "conflicting_output",
                            "invalid_or_conflicting_output",
                        )
                    )
                    for diag in obs_diagnostics
                )
            )
        )

        exclusive_schema = (
            not isinstance(effective_obs, dict)
            or effective_obs.get("schema") == USAGE_SCHEMA
        )
        legacy_bridge_exclusive = bool(usage_obs_events) and all(
            e.get("schema") in {USAGE_SCHEMA, "legacy_bridge_inclusive_input"}
            for e in usage_obs_events
        )
        if "input" in effective_usage and exclusive_schema:
            uncached_input_tokens = effective_usage["input"]
        if "cache" in effective_usage:
            total_cached_tokens = effective_usage["cache"]
        if "output" in effective_usage:
            total_completion_tokens = effective_usage["output"]

        obs_prompt_tokens: int | None = None
        if usage_obs_events and not prompt_tainted:
            last_obs = usage_obs_events[-1]
            cum_prompt = _valid_nonneg_int(last_obs.get("cumulative_prompt_tokens"))
            if cum_prompt is not None:
                obs_prompt_tokens = cum_prompt
            else:
                per_turn_prompts = [
                    _valid_nonneg_int(e.get("prompt_tokens")) for e in usage_obs_events
                ]
                if all(v is not None for v in per_turn_prompts):
                    prompt_sum = sum(v for v in per_turn_prompts if v is not None)
                    if prompt_sum <= 2**63 - 1:
                        obs_prompt_tokens = prompt_sum

        if (
            exclusive_schema
            and uncached_input_tokens is not None
            and total_cached_tokens is not None
        ):
            prompt_sum = uncached_input_tokens + total_cached_tokens
            if prompt_sum <= 2**63 - 1:
                total_prompt_tokens = prompt_sum
        elif (
            obs_prompt_tokens is not None
            and (total_cached_tokens is None or obs_prompt_tokens >= total_cached_tokens)
        ):
            total_prompt_tokens = obs_prompt_tokens
        elif not exclusive_schema:
            if legacy_bridge_exclusive:
                if "input" in effective_usage and total_cached_tokens is not None:
                    prompt_sum = effective_usage["input"] + total_cached_tokens
                    if prompt_sum <= 2**63 - 1:
                        total_prompt_tokens = prompt_sum
            elif "input" in effective_usage:
                if (
                    total_cached_tokens is not None
                    and effective_usage["input"] < total_cached_tokens
                ):
                    prompt_sum = effective_usage["input"] + total_cached_tokens
                    if prompt_sum <= 2**63 - 1:
                        total_prompt_tokens = prompt_sum
                else:
                    total_prompt_tokens = effective_usage["input"]

        if usage_obs_events:
            # Prefer exact cumulative raw counters across all calls when present.
            last_obs = usage_obs_events[-1]
            cum_reasoning = _valid_nonneg_int(last_obs.get("cumulative_reasoning_tokens"))
            if cum_reasoning is not None:
                reasoning_tokens_total = cum_reasoning
            else:
                per_turn_reasoning = [
                    _valid_nonneg_int(e.get("reasoning_tokens")) for e in usage_obs_events
                ]
                if per_turn_reasoning and all(v is not None for v in per_turn_reasoning):
                    reasoning_sum = sum(v for v in per_turn_reasoning if v is not None)
                    if reasoning_sum <= 2**63 - 1:
                        reasoning_tokens_total = reasoning_sum
            if not prompt_tainted and not output_tainted:
                cum_total = _valid_nonneg_int(last_obs.get("cumulative_total_tokens"))
                if cum_total is not None:
                    total_tokens_total = cum_total

        # Fallback to summing direct step metrics only when no explicit usage or
        # token_usage_observation events were present.
        step_metrics_list = [
            step["metrics"]
            for step in steps
            if step.get("source") == "agent" and isinstance(step.get("metrics"), dict)
        ]
        if (
            step_metrics_list
            and explicit_usage is None
            and not effective_usage
            and not usage_obs_events
        ):
            prompts = [_valid_nonneg_int(m.get("prompt_tokens")) for m in step_metrics_list]
            if all(v is not None for v in prompts):
                total_prompt_tokens = sum(v for v in prompts if v is not None)
            completions = [
                _valid_nonneg_int(m.get("completion_tokens")) for m in step_metrics_list
            ]
            if all(v is not None for v in completions):
                total_completion_tokens = sum(v for v in completions if v is not None)
            caches = [_valid_nonneg_int(m.get("cached_tokens")) for m in step_metrics_list]
            if all(v is not None for v in caches):
                total_cached_tokens = sum(v for v in caches if v is not None)
            if (
                total_prompt_tokens is not None
                and total_cached_tokens is not None
                and total_prompt_tokens < total_cached_tokens
            ):
                total_prompt_tokens = None
        if step_metrics_list:
            costs = [_valid_nonneg_float(m.get("cost_usd")) for m in step_metrics_list]
            if all(v is not None for v in costs):
                total_cost_usd = round(sum(v for v in costs if v is not None), 8)

        if (
            total_tokens_total is None
            and total_prompt_tokens is not None
            and total_completion_tokens is not None
            and total_prompt_tokens + total_completion_tokens <= 2**63 - 1
        ):
            total_tokens_total = total_prompt_tokens + total_completion_tokens

        final_metrics: dict[str, Any] = {
            "total_steps": len(steps),
        }
        if total_prompt_tokens is not None:
            final_metrics["total_prompt_tokens"] = total_prompt_tokens
        if total_completion_tokens is not None:
            final_metrics["total_completion_tokens"] = total_completion_tokens
        if total_cached_tokens is not None:
            final_metrics["total_cached_tokens"] = total_cached_tokens
        if total_cost_usd is not None:
            final_metrics["total_cost_usd"] = total_cost_usd

        extra: dict[str, Any] = {}
        if isinstance(effective_obs, dict):
            if effective_obs.get("schema"):
                extra["token_usage_schema"] = str(effective_obs["schema"])
            if effective_obs.get("status"):
                extra["token_usage_status"] = str(effective_obs["status"])
            if isinstance(effective_obs.get("unknown_fields"), list):
                extra["unknown_fields"] = [str(f) for f in effective_obs["unknown_fields"]]
            if isinstance(effective_obs.get("diagnostics"), list):
                extra["diagnostics"] = [str(d) for d in effective_obs["diagnostics"]]
            calls = _valid_nonneg_int(effective_obs.get("calls"))
            if calls is not None:
                extra["calls"] = calls
        if uncached_input_tokens is not None and (
            not isinstance(effective_obs, dict)
            or effective_obs.get("schema") == USAGE_SCHEMA
        ):
            extra["uncached_input_tokens"] = uncached_input_tokens
        if reasoning_tokens_total is not None:
            extra["reasoning_tokens"] = reasoning_tokens_total
        if total_tokens_total is not None:
            extra["total_tokens"] = total_tokens_total
        if extra:
            final_metrics["extra"] = extra
        return final_metrics

    def _reset_live_trajectory(self, run_id: str | None = None) -> Path:
        with self._trajectory_lock:
            self._active_run_id = run_id
            self._live_events = []
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            (self.logs_dir / "trajectory.json").unlink(missing_ok=True)
            path = self.logs_dir / "trajectory.jsonl"
            path.write_text("")
            return path

    def _live_trajectory_sink(self, path: Path, run_id: str | None = None):

        def append_event(event: dict[str, Any]) -> None:
            with self._trajectory_lock:
                if run_id is not None and self._active_run_id != run_id:
                    return
                self._live_events.append(event)
                with path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(event) + "\n")
                if event.get("type") == "token_usage_observation":
                    try:
                        self._write_atif_atomic_unlocked([], list(self._live_events))
                    except Exception:
                        pass

        return append_event

    def _optional_int(self, value: str | int | None) -> int | None:
        if value in (None, "", "null"):
            return None
        return int(value)

    def _optional_positive_int(
        self,
        value: Any,
        *,
        field_name: str,
    ) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool):
            raise ValueError(f"{field_name} must be a positive integer, not a boolean")
        if isinstance(value, str):
            text = value.strip()
            if text in ("", "null"):
                return None
            if not re.fullmatch(r"[+-]?\d+", text):
                raise ValueError(f"{field_name} must be a positive integer, got {value!r}")
            parsed = int(text)
        elif isinstance(value, int):
            parsed = value
        else:
            raise ValueError(f"{field_name} must be a positive integer, got {value!r}")
        if parsed <= 0:
            raise ValueError(f"{field_name} must be positive, got {parsed}")
        return parsed
