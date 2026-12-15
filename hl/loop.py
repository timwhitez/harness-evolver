"""HLLoop — the outer optimization loop.

This is the heart of Heuristic Learning.  The loop:

  1. Run → Execute tasks with current harness
  2. Collect → Extract feedback from results
  3. Analyze → Meta-agent identifies root causes
  4. Edit → Meta-agent edits harness components
  5. Verify → Regression check on previously-solved tasks
  6. Record → Write results, patches, summaries to memory
  7. Repeat → Next iteration

This maps directly to the HL loop from the paper:

  环境反馈 / 测试失败 / 日志异常
  -> coding agent 读 context
  -> 修改 policy / test / memory
  -> 重新运行
  -> 把结果写回 trials 和 summary
  -> 下一轮继续
"""

from __future__ import annotations

import hashlib
import json
import math
import posixpath
import re
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Any

from bench.scoring import Scoring
from bench.worker_metrics import compute_ratio_of_totals_efficiency
from hl.attribution import FailureAttributor
from hl.compression import CompressionEngine
from hl.coupling import CouplingTracker
from hl.frontier import evaluate_candidate_promotion
from hl.goals import (
    GoalStore,
    is_explicit_goal_completion_reason,
    is_explicit_goal_stop_reason,
)
from hl.memory import FileSystemMemory
from hl.model_scope import model_config_from_trial, model_scope_from_trial
from hl.regression_split import is_holdout_task, partition_holdout_tasks
from hl.task_identity import (
    DatasetTaskResolver,
    _normalize_task_text,
    resolve_trial_task_identity,
)
from hl.system import HeuristicSystem
from hl.types import (
    CandidatePromotionDecision,
    FeedbackSignal,
    NonInferiorityGateConfig,
    RegressionSnapshot,
    TrialResult,
    TrialStatus,
    TrialSummary,
    trial_is_infrastructure_failure,
)


@dataclass
class HLLoop:
    """The Heuristic Learning optimization loop.

    Orchestrates the full cycle: run tasks, collect feedback,
    trigger meta-agent analysis, apply improvements, verify,
    and repeat.
    """

    system: HeuristicSystem = field(default_factory=HeuristicSystem)
    memory: FileSystemMemory = field(default_factory=FileSystemMemory)
    coupling: CouplingTracker = field(default_factory=CouplingTracker)
    goal_store: GoalStore = field(default_factory=GoalStore)
    compression: CompressionEngine = field(default_factory=CompressionEngine)

    # Loop progress policy. These fields are kept as compatibility and
    # reporting/audit inputs only; they are not stop conditions for the master
    # HL loop.
    max_iterations: int | None = None
    min_improvement: float = 0.01
    patience: int | None = None

    # State
    iteration: int = 0
    best_score: float = 0.0
    iterations_without_improvement: int = 0
    history: list[TrialSummary] = field(default_factory=list)
    pending_update_baseline_score: float | None = None
    pending_update_baseline_tasks: set[str] = field(default_factory=set)
    pending_update_baseline_summary_id: str = ""

    # Held-out (D_out) split for the Self-Harness acceptance gate. When
    # holdout_fraction > 0, held-out solved-task snapshots are hidden from the
    # Codex proposer's regression contracts so a held-out regression is a genuine
    # anti-overfit signal rather than something the proposer optimized against.
    regression_holdout_fraction: float = 0.0
    regression_holdout_seed: int = 0

    # Campaign/run identity for collision-free summary persistence across
    # independent loops sharing a single FileSystemMemory.
    campaign_id: str = ""
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    resumed_summary_ids: dict[int, str] = field(default_factory=dict)
    resumed_trials: list[TrialResult] = field(default_factory=list, repr=False)
    _owned_summary_ids: set[str] = field(default_factory=set, repr=False)

    def __post_init__(self):
        self.system.set_memory(self.memory)

    @staticmethod
    def _filter_non_verifier_trial_errors(trial: TrialResult) -> list[str]:
        """Return trial.error_log entries excluding raw Harbor verifier outputs/logs."""
        verifier_blobs: set[str] = set()
        raw_vo = str(getattr(trial, "verifier_output", "") or "").strip()
        if raw_vo:
            verifier_blobs.add(raw_vo[:4000])
        meta = getattr(trial, "metadata", None) or {}
        if isinstance(meta, Mapping):
            raw_vl = str(meta.get("verifier_logs") or "").strip()
            if raw_vl:
                verifier_blobs.add(raw_vl[:4000])
            for att in meta.get("attempt_results") or []:
                if not isinstance(att, Mapping):
                    continue
                att_vo = str(att.get("verifier_output") or "").strip()
                if att_vo:
                    verifier_blobs.add(att_vo[:4000])
                att_meta = att.get("metadata")
                if isinstance(att_meta, Mapping):
                    att_vl = str(att_meta.get("verifier_logs") or "").strip()
                    if att_vl:
                        verifier_blobs.add(att_vl[:4000])

        kept: list[str] = []
        for err in getattr(trial, "error_log", []) or []:
            err_text = str(err or "").strip()
            if not err_text:
                continue
            unprefixed = re.sub(r"^\[[^\]]+\]\s*", "", err_text).strip()
            if err_text in verifier_blobs or unprefixed in verifier_blobs:
                continue
            # Drop Harbor verifier log file sections (e.g. "## test-stdout.txt", "## check.log")
            # and serialized reward JSON objects even if truncated or attempt-prefixed.
            if re.match(r"^##\s+\S+", unprefixed):
                continue
            if re.match(r"^\{\s*\"reward\"\s*:", unprefixed):
                continue
            if any(
                blob and (unprefixed in blob or blob in unprefixed)
                for blob in verifier_blobs
                if len(blob) >= 12
            ):
                continue
            kept.append(err_text)
        return kept

    def _allocate_summary_id(self) -> str:
        resumed = self.resumed_summary_ids.pop(self.iteration, None)
        if resumed:
            self._owned_summary_ids.add(resumed)
            return resumed

        safe_campaign = re.sub(
            r"[^A-Za-z0-9._-]+",
            "_",
            str(self.campaign_id or "").strip(),
        ).strip("._-")
        base = (
            f"{safe_campaign}__summary_{self.iteration:03d}"
            if safe_campaign
            else f"summary_{self.iteration:03d}"
        )

        def _exists_on_disk(candidate_id: str) -> bool:
            if candidate_id in self._owned_summary_ids:
                return False
            if hasattr(self.memory, "summary_exists"):
                try:
                    return bool(self.memory.summary_exists(candidate_id))
                except Exception:
                    return False
            summaries_dir = getattr(self.memory, "summaries_dir", None)
            if summaries_dir is not None:
                return (Path(summaries_dir) / f"{candidate_id}.json").exists()
            return False

        if not _exists_on_disk(base):
            self._owned_summary_ids.add(base)
            return base

        candidate = f"{base}__{self.run_id}"
        suffix = 1
        while _exists_on_disk(candidate):
            suffix += 1
            candidate = f"{base}__{self.run_id}_{suffix}"
        self._owned_summary_ids.add(candidate)
        return candidate

    def run_iteration(
        self,
        tasks: list[str],
        task_instructions: dict[str, str],
        task_contexts: dict[str, dict[str, Any]],
        agent_runner,  # HLAgent or HarborRunner
        on_trial_recorded=None,
        task_concurrency: int = 1,
        update_decision=None,
        pre_update_hook=None,
        stop_after_trial=None,
        required_validation_commands: list[str] | None = None,
    ) -> TrialSummary:
        """Execute one full iteration of the HL loop.

        Returns a TrialSummary for this iteration.
        """
        if task_concurrency < 1:
            raise ValueError("task_concurrency must be positive")
        self.iteration += 1
        summary_id = self._allocate_summary_id()

        # ── 1. Run ──
        run_specs: list[tuple[int, str, str, dict[str, Any]]] = []
        for index, task_id in enumerate(tasks):
            instruction = task_instructions.get(task_id, "")
            context = dict(task_contexts.get(task_id, {}))
            previous_errors = self._context_previous_errors(context)

            # Inject task-specific lessons mined from prior campaign analysis.
            # This is context transfer only, not a master/sub-agent/Worker loop
            # stop condition or a time/round/turn/attempt cap.
            if hasattr(self.memory, "task_historical_analysis_lessons"):
                previous_errors.extend(
                    self.memory.task_historical_analysis_lessons(task_id)
                )

            # Inject previous errors into context (HL feedback), stripping raw
            # hidden Harbor verifier outputs/logs (both single-attempt and
            # multi-attempt aggregated forms) so verifier test assertions never
            # leak into the Worker prompt.
            previous_trials = self.memory.list_trials(task_id)
            if previous_trials:
                last_trial = self.memory.get_trial(previous_trials[-1])
                if last_trial.status != TrialStatus.PASSED:
                    previous_errors.extend(
                        self._filter_non_verifier_trial_errors(last_trial)
                    )
            if previous_errors:
                context["previous_errors"] = previous_errors
            run_specs.append((index, task_id, instruction, context))

        task_run_started = time.monotonic()
        results = self._run_iteration_tasks(
            run_specs=run_specs,
            agent_runner=agent_runner,
            task_concurrency=task_concurrency,
            on_trial_recorded=on_trial_recorded,
            summary_id=summary_id,
            stop_after_trial=stop_after_trial,
        )
        task_run_wall_time_seconds = max(0.0, time.monotonic() - task_run_started)

        # Checkpointed trials already have artifacts and must participate in the same summary.
        if self.resumed_trials:
            results = self.resumed_trials + results
            self.system.trial_count += len(self.resumed_trials)
            for trial in self.resumed_trials:
                if trial.status == TrialStatus.PASSED and trial.verified:
                    self.system.record_solved(trial.task_id)
            self.resumed_trials = []

        # ── 2. Collect Feedback ──
        feedback_signals: list[FeedbackSignal] = []
        for channel in self.system.feedback_channels.values():
            for trial in results:
                signal = channel.collect(trial)
                feedback_signals.append(signal)
        if not feedback_signals:
            feedback_signals = [self._feedback_from_trial(trial) for trial in results]

        # ── 3. Build Summary ──
        summary = Scoring.build_summary(summary_id, results)
        self.memory.record_summary(summary)
        self.history.append(summary)
        self._rollback_pending_update_if_worse(summary, results)

        # ── 4. Analyze & Edit (if there are failures) ──
        failures = [s for s in feedback_signals if s.status != TrialStatus.PASSED]
        failed_trials = [t for t in results if t.status != TrialStatus.PASSED]
        accepted_update_count = 0
        diagnostic_trials: list[TrialResult] = []
        diagnostic_wall_time_seconds = 0.0
        self._absorb_repeated_failure_lessons(failures)

        if failed_trials and self.system.update_engine:
            if update_decision is not None and not update_decision(
                summary=summary,
                failed_trials=failed_trials,
            ):
                self.memory.save_component_lesson(
                    "codex_update",
                    (
                        "Skipped Codex update for this iteration because the "
                        "campaign update policy requested more evidence before "
                        "editing the harness."
                    ),
                )
            elif hasattr(self.system.update_engine, "run_update"):
                if pre_update_hook is not None:
                    diagnostic_started = time.monotonic()
                    diagnostic_trials = list(
                        pre_update_hook(
                            summary=summary,
                            failed_trials=failed_trials,
                            agent_runner=agent_runner,
                            task_instructions=task_instructions,
                            task_contexts=task_contexts,
                        )
                        or []
                    )
                    diagnostic_wall_time_seconds = max(
                        0.0,
                        time.monotonic() - diagnostic_started,
                    )
                    for diagnostic in diagnostic_trials:
                        diagnostic.metadata.setdefault("diagnostic", True)
                        self.memory.record_trial(diagnostic)
                        if on_trial_recorded is not None:
                            on_trial_recorded(
                                trial=diagnostic,
                                completed_results=list(results),
                                iteration=self.iteration,
                                summary_id=summary_id,
                                diagnostic=True,
                            )
                        self.system.trial_count += 1
                update_result = self.system.update_engine.run_update(
                    failures=[*failed_trials, *diagnostic_trials],
                    current_harness=self.system.summary(),
                    regression_contracts=self._regression_contracts(),
                    required_validation_commands=(
                        required_validation_commands
                        if required_validation_commands is not None
                        else self._required_validation_commands()
                    ),
                )
                self._attach_codex_update_artifacts(failed_trials, update_result)
                if update_result.review.accepted:
                    accepted_update_count += 1
                    self.system.patch_count += 1
                    summary.patches_applied.append("codex_update:accepted")
                    self._track_pending_update_baseline(summary, results)
                    self._save_regression_snapshots(results, summary.summary_id)
                else:
                    already_handled_rollback = bool(
                        getattr(update_result, "rollback_attempted", False)
                        or getattr(update_result, "rolled_back", False)
                        or any(
                            getattr(v, "code", "")
                            in {"update.rollback_applied", "update.rollback_failed"}
                            for v in getattr(update_result.review, "violations", []) or []
                        )
                    )
                    if (
                        not already_handled_rollback
                        and update_result.review.changed_files
                        and hasattr(self.system.update_engine, "rollback_last")
                    ):
                        self.system.update_engine.rollback_last()
                    self.memory.save_component_lesson(
                        "codex_update",
                        "Rejected Codex update: "
                        + "; ".join(update_result.review.reasons),
                    )
            else:
                findings = self.system.update_engine.analyze_failures(
                    feedback_signals=failures,
                    trials=failed_trials,
                )
                self._record_legacy_update_engine_analysis_only(
                    findings=findings,
                    failed_trials=failed_trials,
                )

        # Persist the final summary after update/review decisions so campaign
        # reports and on-disk memory carry the actual patch lineage.
        self.memory.record_summary(summary)

        # ── 5. Check for improvement ──
        if summary.overall_score > self.best_score + self.min_improvement:
            self.best_score = summary.overall_score
            self.iterations_without_improvement = 0
        else:
            self.iterations_without_improvement += 1

        # ── 6. Check coupling complexity ──
        if self.coupling.needs_compression() or self.system.needs_compression():
            # Signal that compression is needed (meta-agent handles this)
            self._flag_compression_needed()

        self.goal_store.update_usage(
            worker_tokens=self._sum_worker_tokens([*results, *diagnostic_trials]),
            harbor_wall_time_seconds=(
                task_run_wall_time_seconds + diagnostic_wall_time_seconds
            ),
            patch_count=accepted_update_count,
            best_score=self.best_score,
        )

        return summary

    def _context_previous_errors(self, context: dict[str, Any]) -> list[str]:
        raw_errors = context.get("previous_errors")
        if raw_errors is None:
            return []
        if isinstance(raw_errors, list):
            return [str(item) for item in raw_errors]
        return [str(raw_errors)]

    def _run_iteration_tasks(
        self,
        *,
        run_specs: list[tuple[int, str, str, dict[str, Any]]],
        agent_runner: Any,
        task_concurrency: int,
        on_trial_recorded: Any,
        summary_id: str,
        stop_after_trial: Any = None,
    ) -> list[TrialResult]:
        if not run_specs:
            return []
        if task_concurrency <= 1 or len(run_specs) == 1:
            results: list[TrialResult] = []
            for _index, task_id, instruction, context in run_specs:
                trial = agent_runner.run(instruction, context)
                self._record_iteration_trial(
                    trial=trial,
                    task_id=task_id,
                    completed_results=results,
                    on_trial_recorded=on_trial_recorded,
                    summary_id=summary_id,
                    stop_after_trial=stop_after_trial,
                )
            return results

        max_workers = min(task_concurrency, len(run_specs))
        ordered: list[TrialResult | None] = [None] * len(run_specs)
        completed_results: list[TrialResult] = []

        def record_done_future(
            future: Any,
            index: int,
            task_id: str,
            *,
            suppress_worker_errors: bool = False,
        ) -> None:
            if ordered[index] is not None:
                return
            try:
                trial = future.result()
            except Exception:
                if suppress_worker_errors:
                    return
                raise
            ordered[index] = trial
            self._record_iteration_trial(
                trial=trial,
                task_id=task_id,
                completed_results=completed_results,
                on_trial_recorded=on_trial_recorded,
                summary_id=summary_id,
                stop_after_trial=stop_after_trial,
            )

        def drain_completed_futures(futures: dict[Any, tuple[int, str]]) -> None:
            for future in list(futures):
                if not future.done():
                    continue
                index, task_id = futures.pop(future)
                record_done_future(future, index, task_id)

        def drain_all_futures(futures: dict[Any, tuple[int, str]]) -> None:
            for future, (index, task_id) in list(futures.items()):
                futures.pop(future, None)
                record_done_future(
                    future,
                    index,
                    task_id,
                    suppress_worker_errors=True,
                )

        next_index = 0
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures: dict[Any, tuple[int, str]] = {}

            def submit_next() -> None:
                nonlocal next_index
                if next_index >= len(run_specs):
                    return
                index, task_id, instruction, context = run_specs[next_index]
                futures[executor.submit(agent_runner.run, instruction, context)] = (
                    index,
                    task_id,
                )
                next_index += 1

            try:
                for _ in range(max_workers):
                    submit_next()

                while futures:
                    done, _pending = wait(futures, return_when=FIRST_COMPLETED)
                    for future in done:
                        index, task_id = futures.pop(future)
                        record_done_future(future, index, task_id)

                    while (
                        next_index < len(run_specs)
                        and len(futures) < max_workers
                    ):
                        submit_next()
            except BaseException:
                # Terminate active worker-thread Harbor subprocess trees BEFORE
                # draining futures so SIGTERM/SIGINT interrupts shut down
                # immediately without blocking or orphaning process groups,
                # while still preserving any already-finished task evidence.
                self._terminate_runner_processes(agent_runner)
                try:
                    drain_all_futures(futures)
                finally:
                    self._reset_runner_cancellation(agent_runner)
                raise

        return [trial for trial in ordered if trial is not None]

    def _terminate_runner_processes(self, agent_runner: Any) -> None:
        targets: list[Any] = []
        runner_harbor = getattr(agent_runner, "harbor", None)
        if callable(getattr(agent_runner, "terminate_active_processes", None)):
            targets.append(agent_runner)
        elif callable(getattr(runner_harbor, "terminate_active_processes", None)):
            targets.append(runner_harbor)
        own_harbor = getattr(self, "harbor", None)
        if (
            own_harbor is not None
            and own_harbor is not agent_runner
            and own_harbor is not runner_harbor
            and callable(getattr(own_harbor, "terminate_active_processes", None))
        ):
            targets.append(own_harbor)
        for target in targets:
            target.terminate_active_processes()

    def _reset_runner_cancellation(self, agent_runner: Any) -> None:
        targets: list[Any] = []
        runner_harbor = getattr(agent_runner, "harbor", None)
        if callable(getattr(agent_runner, "reset_cancellation", None)):
            targets.append(agent_runner)
        elif callable(getattr(runner_harbor, "reset_cancellation", None)):
            targets.append(runner_harbor)
        own_harbor = getattr(self, "harbor", None)
        if (
            own_harbor is not None
            and own_harbor is not agent_runner
            and own_harbor is not runner_harbor
            and callable(getattr(own_harbor, "reset_cancellation", None))
        ):
            targets.append(own_harbor)
        for target in targets:
            target.reset_cancellation()

    def _record_iteration_trial(
        self,
        *,
        trial: TrialResult,
        task_id: str,
        completed_results: list[TrialResult],
        on_trial_recorded: Any,
        summary_id: str,
        stop_after_trial: Any = None,
    ) -> None:
        self.memory.record_trial(trial)
        completed_results.append(trial)
        if on_trial_recorded is not None:
            on_trial_recorded(
                trial=trial,
                completed_results=list(completed_results),
                iteration=self.iteration,
                summary_id=summary_id,
            )
        self.system.trial_count += 1

        if trial.status == TrialStatus.PASSED and trial.verified:
            self.system.record_solved(task_id)
        if stop_after_trial is not None:
            requested_stop = bool(
                stop_after_trial(
                    trial=trial,
                    completed_results=list(completed_results),
                    iteration=self.iteration,
                    summary_id=summary_id,
                )
            )
            if requested_stop:
                self.memory.save_component_lesson(
                    "loop_limit_contract",
                    (
                        "A stop_after_trial hook requested a stop after "
                        f"{trial.trial_id}, but trial-count and per-round stop "
                        "requests are audit-only. The HL master loop continues "
                        "submitting the remaining tasks in the iteration."
                    ),
                    source_trial_id=trial.trial_id,
                )

    def _flag_compression_needed(self) -> None:
        """Flag that the system needs compression.

        From the paper: "An HS that only grows and never compresses
        will eventually become a big ball of mud."
        """
        plan = self.compression.dry_run()
        if plan.apply and self.memory is not None:
            self.memory.save_component_lesson(
                "compression",
                self.compression.build_codex_instruction(plan),
            )

    def _absorb_repeated_failure_lessons(self, failures: list[FeedbackSignal]) -> None:
        grouped: dict[tuple[str, str], list[FeedbackSignal]] = {}
        for signal in failures:
            category = signal.failure_category or "unknown"
            components = signal.affected_components or ["prompts/system"]
            for component in components[:3]:
                grouped.setdefault((category, component), []).append(signal)

        for (category, component), signals in grouped.items():
            if len(signals) < 2:
                continue
            task_ids = ", ".join(sorted({signal.task_id for signal in signals}))
            trial_ids = ", ".join(signal.trial_id for signal in signals)
            lesson = (
                f"Repeated failure category `{category}` was observed across "
                f"{len(signals)} trial(s). Candidate component: `{component}`. "
                f"Tasks: {task_ids}. Trials: {trial_ids}. "
                "Treat this as attribution evidence, not proof; verify with "
                "trajectory slices and regression before editing the harness."
            )
            self.memory.save_component_lesson(
                component,
                lesson,
                source_trial_id=signals[-1].trial_id,
            )

    def _record_legacy_update_engine_analysis_only(
        self,
        *,
        findings: list[dict[str, Any]],
        failed_trials: list[TrialResult],
    ) -> None:
        """Record legacy updater analysis without allowing direct harness edits.

        The production HL updater is Codex-backed and must edit through
        ``run_update`` so packet evidence, diff review, host validation, and
        rollback metadata stay intact. Older analyzer scaffolds may still be
        useful for deterministic tests, but they must not become a parallel
        patching path.
        """

        update_engine = self.system.update_engine
        engine_name = str(getattr(update_engine, "name", "") or type(update_engine).__name__)
        task_ids = sorted({trial.task_id for trial in failed_trials})
        components: list[str] = []
        for finding in findings:
            if not isinstance(finding, dict):
                continue
            for component in finding.get("affected_components") or []:
                component_text = str(component).strip()
                if component_text:
                    components.append(component_text)
        component_text = ", ".join(sorted(dict.fromkeys(components))[:8]) or "none"
        self.memory.save_component_lesson(
            "codex_update",
            (
                f"Legacy update engine `{engine_name}` produced analysis for "
                f"{len(failed_trials)} failed trial(s): {', '.join(task_ids) or 'none'}. "
                f"Affected components from analysis: {component_text}. "
                "The analysis was recorded as diagnostic evidence only; direct "
                "suggest_edits/apply_patch mutation is disabled so harness edits "
                "must flow through the Codex-backed run_update packet, diff review, "
                "host validation, and rollback path."
            ),
            source_trial_id=failed_trials[-1].trial_id if failed_trials else None,
        )

    def should_continue(self) -> bool:
        """Return whether a non-limit terminal condition has occurred."""
        goal = self.goal_store.get_goal()
        if (
            goal is not None
            and goal.status == "complete"
            and is_explicit_goal_completion_reason(goal.completion_reason)
        ):
            return False
        if (
            goal is not None
            and goal.status == "stopped"
            and is_explicit_goal_stop_reason(goal.completion_reason)
        ):
            return False
        return True

    def get_progress(self) -> dict[str, Any]:
        """Return current progress for monitoring (Mission Control)."""
        return {
            "iteration": self.iteration,
            "best_score": self.best_score,
            "iterations_without_improvement": self.iterations_without_improvement,
            "total_trials": self.system.trial_count,
            "total_patches": self.system.patch_count,
            "solved_tasks": len(self.system.solved_tasks),
            "coupling": self.coupling.summary(),
            "goal": (
                self.goal_store.get_goal().model_dump(mode="json")
                if self.goal_store.get_goal()
                else None
            ),
            "latest_summary": self.history[-1].model_dump() if self.history else None,
        }

    def _sum_worker_tokens(self, results: list[TrialResult]) -> dict[str, int]:
        total = {"input": 0, "output": 0, "cache": 0}
        for result in results:
            for key in total:
                total[key] += int(result.token_usage.get(key, 0))
        return total

    def _feedback_from_trial(self, trial: TrialResult) -> FeedbackSignal:
        tool_success_rate = self._tool_success_rate(trial)
        attribution = FailureAttributor().analyze(
            trial,
            tool_success_rate=tool_success_rate,
        )
        return FeedbackSignal(
            trial_id=trial.trial_id,
            task_id=trial.task_id,
            status=trial.status,
            score=trial.score,
            affected_components=attribution.affected_components,
            failure_category=attribution.failure_category,
            component_confidence=attribution.component_confidence,
            error_summary="\n".join(trial.error_log[:3]),
            tool_call_success_rate=tool_success_rate,
            trajectory_length=len(trial.trajectory),
            wall_time_seconds=trial.wall_time_seconds,
            raw_errors=trial.error_log,
        )

    def _tool_success_rate(self, trial: TrialResult) -> float:
        if not trial.tool_calls:
            return 1.0
        successes = sum(1 for call in trial.tool_calls if call.get("success"))
        return successes / len(trial.tool_calls)

    def _save_regression_snapshots(
        self,
        results: list[TrialResult],
        summary_id: str,
    ) -> None:
        for trial in results:
            if (
                trial.status != TrialStatus.PASSED
                or not trial.verified
                or isinstance(trial.score, bool)
                or not math.isfinite(trial.score)
                or trial.score < 1.0
                or trial.score > 1.0
            ):
                continue
            metadata = trial.metadata if isinstance(trial.metadata, dict) else {}
            if metadata.get("model_identity_conflict") is True or trial.model_used == "multiple":
                continue
            model_scope = model_scope_from_trial(trial)
            if trial.model_used and not model_scope:
                continue
            snapshot = RegressionSnapshot(
                task_id=trial.task_id,
                harness_version=trial.harness_version or self.system.version,
                model_scope=model_scope,
                scope_config=model_config_from_trial(trial),
                component_hashes={
                    name: version.content_hash
                    for name, version in trial.component_versions.items()
                },
                verification_output=trial.verifier_output,
                required_assertions=[
                    f"Task {trial.task_id} must pass Harbor verification with score >= 1.0",
                    f"Source trial: {trial.trial_id}",
                    f"Source summary: {summary_id}",
                    "Snapshot remains pending until post-update regression succeeds.",
                ],
                source_trial_id=trial.trial_id,
                source_summary_id=summary_id,
                validation_status="pending",
            )
            existing = None
            if hasattr(self.memory, "get_regression_snapshot"):
                try:
                    existing = self.memory.get_regression_snapshot(
                        trial.task_id,
                        model_scope=model_scope,
                    )
                except TypeError:
                    existing = self.memory.get_regression_snapshot(trial.task_id)
            if existing is not None and existing.validation_status == "stable":
                # Keep the existing stable baseline intact until the candidate
                # passes all post-update validation gates.
                existing.pending_candidate = snapshot.model_dump(
                    mode="json",
                    exclude={"pending_candidate", "previous_stable_snapshot"},
                )
                self.memory.save_regression(trial.task_id, existing)
                continue
            self.memory.save_regression(trial.task_id, snapshot)

    def _track_pending_update_baseline(
        self,
        summary: TrialSummary,
        results: list[TrialResult],
    ) -> None:
        self.pending_update_baseline_score = summary.overall_score
        self.pending_update_baseline_tasks = {result.task_id for result in results}
        self.pending_update_baseline_summary_id = summary.summary_id

    def _clear_pending_update_baseline(self) -> None:
        self.pending_update_baseline_score = None
        self.pending_update_baseline_tasks = set()
        self.pending_update_baseline_summary_id = ""

    def _rollback_pending_update_if_worse(
        self,
        summary: TrialSummary,
        results: list[TrialResult],
    ) -> None:
        baseline_score = self.pending_update_baseline_score
        if baseline_score is None:
            return
        current_tasks = {result.task_id for result in results}
        if current_tasks != self.pending_update_baseline_tasks:
            self.memory.save_component_lesson(
                "codex_update",
                (
                    "Skipped automatic score-regression rollback because the "
                    "post-update task set was not comparable to baseline summary "
                    f"{self.pending_update_baseline_summary_id}."
                ),
            )
            self._clear_pending_update_baseline()
            return
        if summary.overall_score + self.min_improvement >= baseline_score:
            self._clear_pending_update_baseline()
            return
        update_engine = self.system.update_engine
        if update_engine is None or not hasattr(update_engine, "rollback_last"):
            self._clear_pending_update_baseline()
            return
        if hasattr(update_engine, "rollback_last_accepted"):
            rolled_back = bool(update_engine.rollback_last_accepted())
        else:
            rolled_back = bool(update_engine.rollback_last())
        summary.patches_applied.append("codex_update:rolled_back_worse_score")
        if rolled_back and self.system.patch_count > 0:
            self.system.patch_count -= 1
        self.memory.save_component_lesson(
            "codex_update",
            (
                "Rolled back previous Codex update because the next comparable "
                f"summary score dropped from {baseline_score:.4f} "
                f"({self.pending_update_baseline_summary_id}) to "
                f"{summary.overall_score:.4f} ({summary.summary_id}). "
                f"Rollback applied: {str(rolled_back).lower()}."
            ),
        )
        self._clear_pending_update_baseline()

    def _regression_contracts(self) -> list[str]:
        regressions_dir = getattr(self.memory, "regressions_dir", None)
        if regressions_dir is None:
            return []
        paths = sorted(regressions_dir.rglob("*.json"))
        if self.regression_holdout_fraction <= 0:
            return [str(path) for path in paths]
        # Hide held-out (D_out) snapshots from the proposer so a held-out
        # regression remains a genuine anti-overfit signal.
        from hl.regression_split import is_holdout_task

        contracts: list[str] = []
        for path in paths:
            task_id = self._regression_snapshot_task_id(path)
            if task_id and is_holdout_task(
                task_id,
                fraction=self.regression_holdout_fraction,
                seed=self.regression_holdout_seed,
            ):
                continue
            contracts.append(str(path))
        return contracts

    @staticmethod
    def _regression_snapshot_task_id(path: Any) -> str:
        try:
            data = json.loads(Path(path).read_text())
        except (OSError, ValueError):
            return ""
        return str(data.get("task_id") or "")

    def _required_validation_commands(self) -> list[str]:
        return [
            "pytest tests/ -v",
            "python scripts/regression_check.py --dry-run",
        ]

    def _attach_codex_update_artifacts(
        self,
        failed_trials: list[TrialResult],
        update_result: Any,
    ) -> None:
        if not hasattr(self.memory, "attach_codex_update"):
            return
        for trial in failed_trials:
            self.memory.attach_codex_update(
                trial.trial_id,
                packet_path=getattr(update_result, "packet_path", None),
                events_path=getattr(update_result, "events_path", None),
                final_message_path=getattr(update_result, "final_message_path", None),
                diff_path=getattr(update_result, "diff_path", None),
                record_path=getattr(update_result, "record_path", None),
                summary_path=getattr(update_result, "summary_path", None),
                review=getattr(update_result, "review", None),
            )


    def audit_request_preflight(
        self,
        *,
        tool_registry: Any = None,
        tool_schemas: Any = None,
        system_prompt: Any = None,
        turn_requests: Sequence[Mapping[str, Any]] | None = None,
        repo_root: str | Path | None = None,
        max_tool_schema_bytes: int | None = None,
        max_static_prefix_bytes: int | None = None,
    ) -> KeylessPreflightResult:
        """Run inner-loop keyless static request-prefix and tool-schema footprint check."""
        return audit_worker_request_preflight(
            tool_registry=tool_registry,
            tool_schemas=tool_schemas,
            system_prompt=system_prompt,
            turn_requests=turn_requests,
            repo_root=repo_root,
            max_tool_schema_bytes=max_tool_schema_bytes,
            max_static_prefix_bytes=max_static_prefix_bytes,
        )

    def run_two_speed_validation(
        self,
        *,
        all_task_ids: Sequence[str] | None = None,
        diagnostic_slice_tasks: Sequence[str] | None = None,
        held_out_tasks: Sequence[str] | None = None,
        diagnostic_slice_size: int | None = None,
        holdout_fraction: float | None = None,
        holdout_seed: int | None = None,
        diagnostic_runner: Callable[[list[str]], Sequence[Any]] | None = None,
        held_out_runner: Callable[[list[str]], Sequence[Any]] | None = None,
        agent_runner: Any = None,
        task_instructions: Mapping[str, str] | None = None,
        task_contexts: Mapping[str, dict[str, Any]] | None = None,
        diagnostic_baseline_trials: Sequence[Any] | None = None,
        held_out_baseline_trials: Sequence[Any] | None = None,
        non_inferiority_gate: NonInferiorityGateConfig | None = None,
        token_weights: Any = None,
        rate_card: Any = None,
        min_diagnostic_quality: float = 1.0,
        min_holdout_quality: float = 1.0,
        require_efficiency_on_slice: bool = False,
        require_efficiency_on_holdout: bool = False,
        preflight_kwargs: Mapping[str, Any] | None = None,
        dataset_path: str | Path | None = None,
        task_resolver: DatasetTaskResolver | None = None,
    ) -> TwoSpeedFunnelResult:
        """Execute keyless preflight -> diagnostic slice -> disjoint held-out Harbor funnel."""
        eff_fraction = (
            self.regression_holdout_fraction
            if holdout_fraction is None
            else holdout_fraction
        )
        eff_seed = (
            self.regression_holdout_seed
            if holdout_seed is None
            else holdout_seed
        )
        return run_two_speed_validation_funnel(
            all_task_ids=all_task_ids,
            diagnostic_slice_tasks=diagnostic_slice_tasks,
            held_out_tasks=held_out_tasks,
            diagnostic_slice_size=diagnostic_slice_size,
            holdout_fraction=eff_fraction,
            holdout_seed=eff_seed,
            diagnostic_runner=diagnostic_runner,
            held_out_runner=held_out_runner,
            agent_runner=agent_runner,
            task_instructions=task_instructions,
            task_contexts=task_contexts,
            diagnostic_baseline_trials=diagnostic_baseline_trials,
            held_out_baseline_trials=held_out_baseline_trials,
            non_inferiority_gate=non_inferiority_gate,
            token_weights=token_weights,
            rate_card=rate_card,
            min_diagnostic_quality=min_diagnostic_quality,
            min_holdout_quality=min_holdout_quality,
            require_efficiency_on_slice=require_efficiency_on_slice,
            require_efficiency_on_holdout=require_efficiency_on_holdout,
            preflight_kwargs=preflight_kwargs,
            dataset_path=dataset_path,
            task_resolver=task_resolver,
        )


@dataclass(frozen=True)
class KeylessPreflightResult:
    """Outcome of zero-API-key static request-prefix stability and schema footprint check."""

    passed: bool
    prefix_byte_stable: bool
    schemas_valid: bool
    footprint_within_budget: bool
    rust_core_contract_verified: bool
    tool_count: int
    tool_schemas_utf8_bytes: int
    per_tool_schema_bytes: dict[str, int]
    system_prompt_utf8_bytes: int
    static_prefix_utf8_bytes: int
    static_prefix_sha256: str
    max_tool_schema_bytes: int | None = None
    max_static_prefix_bytes: int | None = None
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "prefix_byte_stable": self.prefix_byte_stable,
            "schemas_valid": self.schemas_valid,
            "footprint_within_budget": self.footprint_within_budget,
            "rust_core_contract_verified": self.rust_core_contract_verified,
            "tool_count": self.tool_count,
            "tool_schemas_utf8_bytes": self.tool_schemas_utf8_bytes,
            "per_tool_schema_bytes": dict(self.per_tool_schema_bytes),
            "system_prompt_utf8_bytes": self.system_prompt_utf8_bytes,
            "static_prefix_utf8_bytes": self.static_prefix_utf8_bytes,
            "static_prefix_sha256": self.static_prefix_sha256,
            "max_tool_schema_bytes": self.max_tool_schema_bytes,
            "max_static_prefix_bytes": self.max_static_prefix_bytes,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class TwoSpeedFunnelResult:
    """Outcome of two-speed validation funnel (preflight -> diagnostic slice -> Harbor)."""

    promoted: bool
    stopped_at_stage: str
    preflight: KeylessPreflightResult | None
    diagnostic_slice_tasks: list[str]
    held_out_tasks: list[str]
    diagnostic_slice_ran: bool
    held_out_ran: bool
    diagnostic_trials: list[Any] = field(default_factory=list)
    held_out_trials: list[Any] = field(default_factory=list)
    diagnostic_decision: CandidatePromotionDecision | None = None
    held_out_decision: CandidatePromotionDecision | None = None
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "promoted": self.promoted,
            "stopped_at_stage": self.stopped_at_stage,
            "preflight": self.preflight.to_dict() if self.preflight is not None else None,
            "diagnostic_slice_tasks": list(self.diagnostic_slice_tasks),
            "held_out_tasks": list(self.held_out_tasks),
            "diagnostic_slice_ran": self.diagnostic_slice_ran,
            "held_out_ran": self.held_out_ran,
            "diagnostic_trial_ids": [
                str(getattr(t, "trial_id", "") or "") for t in self.diagnostic_trials
            ],
            "held_out_trial_ids": [
                str(getattr(t, "trial_id", "") or "") for t in self.held_out_trials
            ],
            "diagnostic_decision": (
                self.diagnostic_decision.model_dump(mode="json")
                if self.diagnostic_decision is not None
                else None
            ),
            "held_out_decision": (
                self.held_out_decision.model_dump(mode="json")
                if self.held_out_decision is not None
                else None
            ),
            "reasons": list(self.reasons),
        }


def _default_worker_tool_registry() -> Any:
    from harness.tools.done import DoneTool
    from harness.tools.file_edit import FileEditTool
    from harness.tools.file_read import FileReadTool
    from harness.tools.file_write import FileWriteTool
    from harness.tools.goal import GoalReadTool
    from harness.tools.registry import ToolRegistry
    from harness.tools.search import GlobTool, GrepTool
    from harness.tools.shell import ShellTool
    from harness.tools.todo import TodoReadTool, TodoStore, TodoWriteTool
    from harness.tools.verify import VerifyTool

    todo_store = TodoStore()
    registry = ToolRegistry()
    for tool in (
        ShellTool(),
        FileReadTool(),
        FileEditTool(),
        FileWriteTool(),
        GrepTool(),
        GlobTool(),
        TodoReadTool(store=todo_store),
        TodoWriteTool(store=todo_store),
        GoalReadTool(),
        VerifyTool(),
        DoneTool(),
    ):
        registry.register(tool)
    return registry


def _inspect_rust_worker_prefix_source(repo_root: Path) -> tuple[str | None, bool, list[str]]:
    rust_main = repo_root / "crates" / "hl-worker-core" / "src" / "main.rs"
    if not rust_main.is_file():
        return None, False, ["missing_rust_worker_source"]
    text = rust_main.read_text(encoding="utf-8")
    reasons: list[str] = []
    required_markers = (
        "fn render_system_prompt(",
        "fn request_size_bytes(",
        "fn public_worker_messages(",
    )
    for marker in required_markers:
        if marker not in text:
            reasons.append(f"missing_rust_contract:{marker}")
    match = re.search(
        r"fn\s+default_system_prompt\(\)\s*->\s*String\s*\{\s*r#\"(.*?)\"#\s*\.to_string\(\)",
        text,
        flags=re.DOTALL,
    )
    prompt_literal = match.group(1) if match else None
    if prompt_literal is None:
        reasons.append("unable_to_extract_default_system_prompt")
    return prompt_literal, not reasons, reasons


def _serialize_compact_utf8(payload: Any) -> bytes:
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _validate_openai_tool_schemas(
    schemas: Sequence[Mapping[str, Any]],
) -> tuple[bool, dict[str, int], list[str]]:
    reasons: list[str] = []
    per_tool_bytes: dict[str, int] = {}
    seen_names: set[str] = set()
    if not schemas:
        return False, {}, ["empty_tool_schemas"]
    for idx, schema in enumerate(schemas):
        if not isinstance(schema, Mapping):
            reasons.append(f"tool_schema_{idx}_not_mapping")
            continue
        if schema.get("type") != "function":
            reasons.append(f"tool_schema_{idx}_invalid_type")
        fn = schema.get("function")
        if not isinstance(fn, Mapping):
            reasons.append(f"tool_schema_{idx}_missing_function")
            continue
        name = str(fn.get("name") or "").strip()
        if not name:
            reasons.append(f"tool_schema_{idx}_empty_name")
            continue
        if name in seen_names:
            reasons.append(f"duplicate_tool_schema_name:{name}")
        seen_names.add(name)
        desc = str(fn.get("description") or "").strip()
        if not desc:
            reasons.append(f"tool_schema_{name}_empty_description")
        params = fn.get("parameters")
        if not isinstance(params, Mapping):
            reasons.append(f"tool_schema_{name}_invalid_parameters")
        per_tool_bytes[name] = len(_serialize_compact_utf8(schema))
    return not reasons, per_tool_bytes, reasons


def audit_worker_request_preflight(
    *,
    tool_registry: Any = None,
    tool_schemas: (
        Sequence[Mapping[str, Any]] | Callable[[], Sequence[Mapping[str, Any]]] | None
    ) = None,
    system_prompt: str | Callable[[], str] | None = None,
    turn_requests: Sequence[Mapping[str, Any]] | None = None,
    repo_root: str | Path | None = None,
    simulated_turns: int = 3,
    max_tool_schema_bytes: int | None = None,
    max_static_prefix_bytes: int | None = None,
) -> KeylessPreflightResult:
    """Keyless offline request-assembly static prefix stability and schema footprint check.

    Verifies that single-window request assembly keeps byte-identical static prefix
    (rendered system message + serialized tool schemas, and initial task message
    across multi-turn request traces when supplied) and audits the UTF-8 byte
    holding footprint of inline tool definitions before running containers.
    """
    resolved_root = (
        Path(repo_root)
        if repo_root is not None
        else Path(__file__).resolve().parents[1]
    )
    rust_prompt, rust_ok, rust_reasons = _inspect_rust_worker_prefix_source(resolved_root)
    reasons: list[str] = []
    if system_prompt is None and not rust_ok:
        reasons.extend(rust_reasons)

    registry = tool_registry
    if registry is None and tool_schemas is None and not turn_requests:
        registry = _default_worker_tool_registry()

    def _assemble_once() -> tuple[bytes, bytes, list[Mapping[str, Any]]]:
        if callable(tool_schemas):
            cur_schemas = list(tool_schemas())
        elif tool_schemas is not None:
            cur_schemas = list(tool_schemas)
        elif registry is not None:
            cur_schemas = list(registry.get_schemas())
        else:
            cur_schemas = []

        if callable(system_prompt):
            base_sys = str(system_prompt())
        elif system_prompt is not None:
            base_sys = str(system_prompt)
        else:
            base_sys = str(rust_prompt or "")

        descriptions = registry.render_descriptions().strip() if registry is not None else ""
        parts = [base_sys.strip()]
        if descriptions:
            parts.append(f"## Available Tools\n\n{descriptions}")
        rendered_sys = "\n\n".join(part for part in parts if part)
        sys_msg_bytes = _serialize_compact_utf8({"role": "system", "content": rendered_sys})
        schema_bytes = _serialize_compact_utf8(cur_schemas)
        return sys_msg_bytes, schema_bytes, cur_schemas

    prefix_stable = True
    if turn_requests is not None:
        req_list = list(turn_requests)
        if not req_list:
            reasons.append("empty_turn_requests")
            prefix_stable = False
            first_sys_bytes = b""
            first_schema_bytes = b"[]"
            first_schemas: list[Mapping[str, Any]] = []
        else:
            first_msgs = list(req_list[0].get("messages") or [])
            first_schemas = list(req_list[0].get("tools") or [])
            has_sys = (
                bool(first_msgs)
                and isinstance(first_msgs[0], Mapping)
                and first_msgs[0].get("role") == "system"
            )
            first_sys_bytes = _serialize_compact_utf8(first_msgs[0]) if has_sys else b""
            if not first_sys_bytes:
                reasons.append("missing_system_message_in_turn_0")
                prefix_stable = False
            has_task = (
                len(first_msgs) >= 2
                and isinstance(first_msgs[1], Mapping)
                and first_msgs[1].get("role") == "user"
            )
            first_task_bytes = _serialize_compact_utf8(first_msgs[1]) if has_task else None
            first_schema_bytes = _serialize_compact_utf8(first_schemas)
            for turn_idx, req in enumerate(req_list[1:], start=1):
                msgs = list(req.get("messages") or [])
                schemas_t = list(req.get("tools") or [])
                sys_t = _serialize_compact_utf8(msgs[0]) if msgs else b""
                schema_t = _serialize_compact_utf8(schemas_t)
                if sys_t != first_sys_bytes:
                    prefix_stable = False
                    reasons.append(f"unstable_system_prefix_bytes_at_turn_{turn_idx}")
                if schema_t != first_schema_bytes:
                    prefix_stable = False
                    reasons.append(f"unstable_tool_schema_bytes_at_turn_{turn_idx}")
                if first_task_bytes is not None:
                    if len(msgs) < 2:
                        prefix_stable = False
                        reasons.append(f"missing_initial_task_prefix_at_turn_{turn_idx}")
                    elif not isinstance(msgs[1], Mapping) or msgs[1].get("role") != "user":
                        prefix_stable = False
                        reasons.append(f"changed_initial_task_role_at_turn_{turn_idx}")
                    elif _serialize_compact_utf8(msgs[1]) != first_task_bytes:
                        prefix_stable = False
                        reasons.append(f"unstable_initial_task_prefix_bytes_at_turn_{turn_idx}")
    else:
        rounds = max(2, int(simulated_turns))
        first_sys_bytes, first_schema_bytes, first_schemas = _assemble_once()
        for turn_idx in range(1, rounds):
            next_sys_bytes, next_schema_bytes, _ = _assemble_once()
            if next_sys_bytes != first_sys_bytes:
                prefix_stable = False
                reasons.append(f"unstable_system_prefix_bytes_at_turn_{turn_idx}")
            if next_schema_bytes != first_schema_bytes:
                prefix_stable = False
                reasons.append(f"unstable_tool_schema_bytes_at_turn_{turn_idx}")

    schemas_valid, per_tool_bytes, schema_reasons = _validate_openai_tool_schemas(first_schemas)
    reasons.extend(schema_reasons)

    sys_byte_len = len(first_sys_bytes)
    schema_byte_len = len(first_schema_bytes)
    total_prefix_bytes = sys_byte_len + schema_byte_len
    prefix_hash = hashlib.sha256(first_sys_bytes + b"\n" + first_schema_bytes).hexdigest()

    footprint_ok = True
    if max_tool_schema_bytes is not None and schema_byte_len > max_tool_schema_bytes:
        footprint_ok = False
        reasons.append(
            f"tool_schema_footprint_exceeded:{schema_byte_len}>{max_tool_schema_bytes}"
        )
    if max_static_prefix_bytes is not None and total_prefix_bytes > max_static_prefix_bytes:
        footprint_ok = False
        reasons.append(
            f"static_prefix_footprint_exceeded:{total_prefix_bytes}>{max_static_prefix_bytes}"
        )

    source_ready = rust_ok or system_prompt is not None or turn_requests is not None
    passed = prefix_stable and schemas_valid and footprint_ok and source_ready
    return KeylessPreflightResult(
        passed=passed,
        prefix_byte_stable=prefix_stable,
        schemas_valid=schemas_valid,
        footprint_within_budget=footprint_ok,
        rust_core_contract_verified=rust_ok,
        tool_count=len(first_schemas),
        tool_schemas_utf8_bytes=schema_byte_len,
        per_tool_schema_bytes=per_tool_bytes,
        system_prompt_utf8_bytes=sys_byte_len,
        static_prefix_utf8_bytes=total_prefix_bytes,
        static_prefix_sha256=prefix_hash,
        max_tool_schema_bytes=max_tool_schema_bytes,
        max_static_prefix_bytes=max_static_prefix_bytes,
        reasons=reasons,
    )


def _validate_diagnostic_slice_size(diagnostic_slice_size: int | None) -> None:
    if diagnostic_slice_size is None:
        return
    if isinstance(diagnostic_slice_size, bool) or not isinstance(diagnostic_slice_size, int):
        raise TypeError("diagnostic_slice_size must be an integer or None")
    if diagnostic_slice_size < 0:
        raise ValueError("diagnostic_slice_size must be >= 0")


def select_disjoint_diagnostic_slice(
    task_ids: Sequence[str],
    *,
    holdout_fraction: float = 0.2,
    holdout_seed: int = 0,
    diagnostic_slice_size: int | None = None,
) -> tuple[list[str], list[str]]:
    """Partition ``task_ids`` into a small held-in diagnostic slice and a disjoint held-out set."""
    _validate_diagnostic_slice_size(diagnostic_slice_size)
    held_in, held_out = partition_holdout_tasks(
        list(task_ids),
        fraction=holdout_fraction,
        seed=holdout_seed,
    )
    if diagnostic_slice_size is None:
        diag_slice = list(held_in)
    elif diagnostic_slice_size == 0:
        diag_slice = []
    else:
        diag_slice = list(islice(held_in, diagnostic_slice_size))
    return diag_slice, held_out


def _execute_task_slice(
    slice_tasks: list[str],
    *,
    slice_runner: Callable[[list[str]], Sequence[Any]] | None,
    agent_runner: Any,
    task_instructions: Mapping[str, str] | None,
    task_contexts: Mapping[str, dict[str, Any]] | None,
) -> list[Any]:
    if not slice_tasks:
        return []
    if slice_runner is not None:
        return list(slice_runner(list(slice_tasks)))
    if agent_runner is None:
        raise ValueError(
            "Either slice_runner or agent_runner must be provided to execute validation tasks"
        )
    instructions = task_instructions or {}
    contexts = task_contexts or {}
    outputs: list[Any] = []
    for tid in slice_tasks:
        ctx = dict(contexts.get(tid) or {"task_id": tid})
        ctx.setdefault("task_id", tid)
        outputs.append(agent_runner.run(str(instructions.get(tid) or ""), ctx))
    return outputs


def _evaluate_stage_trials(
    stage_name: str,
    candidate_trials: Sequence[Any],
    *,
    baseline_trials: Sequence[Any] | None,
    gate: NonInferiorityGateConfig | None,
    token_weights: Any,
    rate_card: Any,
    min_quality: float,
    require_efficiency_promotion: bool,
    dataset_path: str | Path | None = None,
    task_resolver: DatasetTaskResolver | None = None,
) -> tuple[bool, CandidatePromotionDecision | None, list[str]]:
    if baseline_trials is not None:
        decision = evaluate_candidate_promotion(
            baseline_trials=baseline_trials,
            candidate_trials=candidate_trials,
            gate=gate,
            token_weights=token_weights,
            rate_card=rate_card,
            dataset_path=dataset_path,
            task_resolver=task_resolver,
        )
        if require_efficiency_promotion:
            ok = decision.promoted
        else:
            ok = decision.non_inferiority_passed and (
                decision.promoted
                or decision.classification.value == "cost_quality_tradeoff"
                or (
                    decision.baseline_cost is not None
                    and decision.candidate_cost is not None
                    and decision.candidate_cost <= decision.baseline_cost + 1e-12
                    and decision.quality_delta >= -1e-12
                )
            )
        reasons = (
            []
            if ok
            else [f"{stage_name}_rejected:{decision.classification.value}", *decision.reasons]
        )
        return ok, decision, reasons

    if require_efficiency_promotion:
        return (
            False,
            None,
            [f"{stage_name}_insufficient_evidence:missing_baseline_for_efficiency_promotion"],
        )

    metrics = compute_ratio_of_totals_efficiency(
        candidate_trials,
        token_weights=token_weights,
        rate_card=rate_card,
    )
    if metrics.scheduled_runs == 0:
        return False, None, [f"{stage_name}_empty_scheduled_runs"]
    if metrics.suite_quality + 1e-12 < min_quality:
        return (
            False,
            None,
            [f"{stage_name}_quality_below_minimum:{metrics.suite_quality:.4f}<{min_quality:.4f}"],
        )
    return True, None, []


def _extract_trial_task_id(trial: Any) -> str:
    if isinstance(trial, Mapping):
        return str(trial.get("task_id") or "").strip()
    return str(getattr(trial, "task_id", "") or "").strip()


def _extract_trial_harbor_path(trial: Any) -> str:
    if isinstance(trial, Mapping):
        meta = trial.get("metadata")
    else:
        meta = getattr(trial, "metadata", None)
    if not isinstance(meta, Mapping):
        return ""
    harbor_task_id = meta.get("harbor_task_id")
    raw_path = ""
    if isinstance(harbor_task_id, Mapping):
        raw_path = str(harbor_task_id.get("path") or "").strip()
    elif isinstance(harbor_task_id, str) and (
        "/" in harbor_task_id or "\\" in harbor_task_id
    ):
        raw_path = harbor_task_id.strip()
    if not raw_path:
        return ""
    normalized = posixpath.normpath(raw_path.replace("\\", "/"))
    if normalized in {"", ".", "..", "/"} or "/" not in normalized:
        return ""
    return normalized


def _build_two_speed_stage_resolver(
    *,
    base_resolver: DatasetTaskResolver,
    requested_tasks: Sequence[str],
    observed_trials: Sequence[Any],
    dataset_path: str | Path | None,
    explicit_resolver: DatasetTaskResolver | None,
    known_task_ids: Sequence[str],
) -> DatasetTaskResolver:
    if explicit_resolver is not None:
        return explicit_resolver
    if base_resolver.dataset_root is not None:
        return DatasetTaskResolver.from_dataset_path(
            dataset_path,
            known_task_ids=known_task_ids,
        )

    cleaned_requested = [
        str(t or "").strip().replace("\\", "/")
        for t in requested_tasks
        if str(t or "").strip()
    ]
    if not cleaned_requested or any("/" in t for t in cleaned_requested):
        return DatasetTaskResolver.from_dataset_path(
            None,
            known_task_ids=known_task_ids,
        )

    structured_paths = [
        path for trial in observed_trials if (path := _extract_trial_harbor_path(trial))
    ]
    if not structured_paths:
        return DatasetTaskResolver.from_dataset_path(
            None,
            known_task_ids=known_task_ids,
        )

    parent_dirs = {
        posixpath.dirname(path)
        for path in structured_paths
        if posixpath.dirname(path) not in {"", ".", "/"}
    }
    if len(parent_dirs) != 1:
        return DatasetTaskResolver.from_dataset_path(
            None,
            known_task_ids=known_task_ids,
        )

    parent_dir = next(iter(parent_dirs))
    dataset_name = posixpath.basename(parent_dir)
    if not dataset_name or dataset_name in {".", ".."}:
        return DatasetTaskResolver.from_dataset_path(
            None,
            known_task_ids=known_task_ids,
        )

    canonical_ids: set[str] = set()
    by_bare_dataset: dict[str, set[str]] = {}
    by_abs_path: dict[str, str] = {}
    by_rel_path: dict[str, str] = {}
    by_bare_known: dict[str, set[str]] = {}
    for bare in cleaned_requested:
        canonical = f"{dataset_name}/{bare}"
        canonical_ids.add(canonical)
        by_bare_dataset.setdefault(bare, set()).add(canonical)
        full_path = f"{parent_dir}/{bare}"
        by_abs_path[full_path] = canonical
        by_rel_path[full_path] = canonical
        by_rel_path[canonical] = canonical
        try:
            resolved_full = posixpath.normpath(
                str(Path(full_path).resolve()).replace("\\", "/")
            )
            if resolved_full and "/" in resolved_full:
                by_abs_path[resolved_full] = canonical
        except OSError:
            pass
    for raw_known in known_task_ids:
        norm_known = posixpath.normpath(str(raw_known or "").strip().replace("\\", "/"))
        if "/" in norm_known and norm_known not in {".", "..", "/"}:
            bare_known = norm_known.rsplit("/", 1)[-1]
            if bare_known:
                by_bare_known.setdefault(bare_known, set()).add(norm_known)

    return DatasetTaskResolver(
        dataset_root=Path(parent_dir),
        canonical_ids=canonical_ids,
        by_bare_dataset=by_bare_dataset,
        by_bare_known=by_bare_known,
        by_abs_path=by_abs_path,
        by_rel_path=by_rel_path,
    )


def _resolve_canonical_task_list(
    task_ids: Sequence[str],
    resolver: DatasetTaskResolver,
    *,
    label: str,
) -> tuple[list[str], list[str]]:
    canonical_list: list[str] = []
    seen: set[str] = set()
    duplicates: list[str] = []
    errors: list[str] = []
    for raw in task_ids:
        text = str(raw or "").strip()
        if not text:
            errors.append(f"{label}:empty_task_id")
            continue
        resolved = resolver.resolve(text)
        if resolved.status != "resolved" or not resolved.canonical_id:
            errors.append(f"{label}:unresolved_task_id:{text}")
            continue
        cid = resolved.canonical_id
        if cid in seen:
            duplicates.append(cid)
        else:
            seen.add(cid)
            canonical_list.append(cid)
    if duplicates:
        errors.append(f"{label}:duplicate_tasks:{','.join(sorted(set(duplicates)))}")
    return canonical_list, errors


def _validate_stage_receipt_tasks(
    stage_name: str,
    expected_canonical_ids: Sequence[str],
    trials: Sequence[Any],
    resolver: DatasetTaskResolver,
    *,
    role: str = "candidate",
    forbidden_canonical_ids: set[str] | None = None,
) -> tuple[list[str], set[str]]:
    expected_set = set(expected_canonical_ids)
    observed: set[str] = set()
    duplicates: list[str] = []
    errors: list[str] = []

    for idx, trial in enumerate(trials):
        raw_tid = _extract_trial_task_id(trial)
        if not raw_tid:
            errors.append(f"{stage_name}_{role}_missing_task_id_at_{idx}")
            continue
        if isinstance(trial, Mapping):
            from hl.types import TaskDifficulty, TaskDomain

            meta = trial.get("metadata") if isinstance(trial.get("metadata"), Mapping) else {}
            probe = TrialResult(
                trial_id=str(trial.get("trial_id") or f"{stage_name}_{idx}"),
                task_id=raw_tid,
                task_domain=TaskDomain.SOFTWARE_ENGINEERING,
                task_difficulty=TaskDifficulty.MEDIUM,
                status=TrialStatus.UNVERIFIED,
                metadata=dict(meta),
            )
            resolved = resolve_trial_task_identity(probe, resolver)
        else:
            resolved = resolve_trial_task_identity(trial, resolver)
        if resolved.status != "resolved" or not resolved.canonical_id:
            errors.append(
                f"{stage_name}_{role}_unresolved_task_id:{raw_tid}({resolved.status})"
            )
            continue
        cid = resolved.canonical_id
        if cid in observed:
            duplicates.append(cid)
        observed.add(cid)

    if duplicates:
        errors.append(
            f"{stage_name}_{role}_duplicate_tasks:{','.join(sorted(set(duplicates)))}"
        )
    if forbidden_canonical_ids:
        reused = sorted(observed & forbidden_canonical_ids)
        if reused:
            errors.append(
                f"{stage_name}_{role}_cross_stage_task_reuse:{','.join(reused)}"
            )
    missing = sorted(expected_set - observed)
    if missing:
        errors.append(f"{stage_name}_{role}_missing_tasks:{','.join(missing)}")
    unexpected = sorted(observed - expected_set)
    if unexpected:
        errors.append(f"{stage_name}_{role}_unexpected_tasks:{','.join(unexpected)}")
    return errors, observed


def run_two_speed_validation_funnel(
    *,
    all_task_ids: Sequence[str] | None = None,
    diagnostic_slice_tasks: Sequence[str] | None = None,
    held_out_tasks: Sequence[str] | None = None,
    diagnostic_slice_size: int | None = None,
    holdout_fraction: float = 0.2,
    holdout_seed: int = 0,
    diagnostic_runner: Callable[[list[str]], Sequence[Any]] | None = None,
    held_out_runner: Callable[[list[str]], Sequence[Any]] | None = None,
    agent_runner: Any = None,
    task_instructions: Mapping[str, str] | None = None,
    task_contexts: Mapping[str, dict[str, Any]] | None = None,
    diagnostic_baseline_trials: Sequence[Any] | None = None,
    held_out_baseline_trials: Sequence[Any] | None = None,
    non_inferiority_gate: NonInferiorityGateConfig | None = None,
    token_weights: Any = None,
    rate_card: Any = None,
    min_diagnostic_quality: float = 1.0,
    min_holdout_quality: float = 1.0,
    require_efficiency_on_slice: bool = False,
    require_efficiency_on_holdout: bool = False,
    preflight_kwargs: Mapping[str, Any] | None = None,
    dataset_path: str | Path | None = None,
    task_resolver: DatasetTaskResolver | None = None,
) -> TwoSpeedFunnelResult:
    """Run two-speed candidate validation funnel before held-out Harbor promotion.

    1. Verify diagnostic slice and held-out Harbor split are disjoint (via ``regression_split.py``).
    2. Run keyless static request-prefix byte stability and inline tool schema footprint audit.
    3. Run small diagnostic-slice gate; short-circuit before Harbor holdout on failure.
    4. Run disjoint held-out Harbor evaluation.
    """
    _validate_diagnostic_slice_size(diagnostic_slice_size)
    if diagnostic_slice_tasks is not None and held_out_tasks is not None:
        diag_list = list(diagnostic_slice_tasks)
        holdout_list = list(held_out_tasks)
    elif all_task_ids is not None:
        auto_diag, auto_holdout = select_disjoint_diagnostic_slice(
            all_task_ids,
            holdout_fraction=holdout_fraction,
            holdout_seed=holdout_seed,
            diagnostic_slice_size=diagnostic_slice_size,
        )
        diag_list = (
            list(diagnostic_slice_tasks) if diagnostic_slice_tasks is not None else auto_diag
        )
        holdout_list = list(held_out_tasks) if held_out_tasks is not None else auto_holdout
    else:
        diag_list = list(diagnostic_slice_tasks or [])
        holdout_list = list(held_out_tasks or [])

    known_ids = list(diag_list) + list(holdout_list)
    for extra_trials in (diagnostic_baseline_trials, held_out_baseline_trials):
        if extra_trials:
            for item in extra_trials:
                tid = _extract_trial_task_id(item)
                if tid:
                    known_ids.append(tid)
    resolver = (
        task_resolver
        if task_resolver is not None
        else DatasetTaskResolver.from_dataset_path(dataset_path, known_task_ids=known_ids)
    )
    diag_canonical, diag_id_errors = _resolve_canonical_task_list(
        diag_list,
        resolver,
        label="diagnostic_slice",
    )
    holdout_canonical, holdout_id_errors = _resolve_canonical_task_list(
        holdout_list,
        resolver,
        label="held_out_harbor",
    )

    diag_canonical_set = set(diag_canonical)
    holdout_canonical_set = set(holdout_canonical)
    overlap = sorted(diag_canonical_set & holdout_canonical_set)
    # Also reject cross-stage overlap between a dataset-qualified task ID
    # (e.g., "ds1/a") and a bare unqualified ID ("a", "./a", " a ") when no
    # dataset disambiguates.
    diag_bare = {
        resolver.resolve(t).bare_name or t for t in diag_list if t
    }
    holdout_bare = {
        resolver.resolve(t).bare_name or t for t in holdout_list if t
    }
    bare_overlap = sorted(
        name
        for name in (diag_bare & holdout_bare)
        if name in diag_canonical_set or name in holdout_canonical_set
    )
    for item in bare_overlap:
        if item not in overlap:
            overlap.append(item)
    overlap = sorted(set(overlap))
    holdout_contaminated: list[str] = []
    if holdout_fraction > 0:
        contaminated_set: set[str] = set()
        for raw_t in diag_list:
            if not raw_t:
                continue
            norm_t = _normalize_task_text(raw_t)
            resolved_t = resolver.resolve(raw_t)
            candidates_to_check = [raw_t]
            if norm_t and norm_t not in candidates_to_check:
                candidates_to_check.append(norm_t)
            if (
                resolved_t.status == "resolved"
                and resolved_t.canonical_id
                and (not resolved_t.in_dataset or "/" in norm_t)
                and resolved_t.canonical_id not in candidates_to_check
            ):
                candidates_to_check.append(resolved_t.canonical_id)
            if any(
                is_holdout_task(candidate, fraction=holdout_fraction, seed=holdout_seed)
                for candidate in candidates_to_check
            ):
                contaminated_set.add(norm_t or raw_t)
        holdout_contaminated = sorted(contaminated_set)
    if overlap or holdout_contaminated or diag_id_errors or holdout_id_errors:
        disjoint_reasons: list[str] = [*diag_id_errors, *holdout_id_errors]
        if overlap:
            disjoint_reasons.append("diagnostic_slice_overlaps_holdout:" + ",".join(overlap))
        if holdout_contaminated:
            disjoint_reasons.append(
                "diagnostic_slice_contains_holdout_task:" + ",".join(holdout_contaminated)
            )
        return TwoSpeedFunnelResult(
            promoted=False,
            stopped_at_stage="disjointness_check",
            preflight=None,
            diagnostic_slice_tasks=diag_list,
            held_out_tasks=holdout_list,
            diagnostic_slice_ran=False,
            held_out_ran=False,
            reasons=disjoint_reasons,
        )

    preflight = audit_worker_request_preflight(**dict(preflight_kwargs or {}))
    if not preflight.passed:
        return TwoSpeedFunnelResult(
            promoted=False,
            stopped_at_stage="keyless_preflight",
            preflight=preflight,
            diagnostic_slice_tasks=diag_list,
            held_out_tasks=holdout_list,
            diagnostic_slice_ran=False,
            held_out_ran=False,
            reasons=["keyless_preflight_failed", *preflight.reasons],
        )

    if not diag_list:
        return TwoSpeedFunnelResult(
            promoted=False,
            stopped_at_stage="diagnostic_slice",
            preflight=preflight,
            diagnostic_slice_tasks=diag_list,
            held_out_tasks=holdout_list,
            diagnostic_slice_ran=False,
            held_out_ran=False,
            reasons=["empty_diagnostic_slice"],
        )

    diag_trials = _execute_task_slice(
        diag_list,
        slice_runner=diagnostic_runner,
        agent_runner=agent_runner,
        task_instructions=task_instructions,
        task_contexts=task_contexts,
    )
    diag_stage_known_ids = [
        *known_ids,
        *(_extract_trial_task_id(t) for t in diag_trials if _extract_trial_task_id(t)),
    ]
    diag_receipt_resolver = _build_two_speed_stage_resolver(
        base_resolver=resolver,
        requested_tasks=[*diag_list, *holdout_list],
        observed_trials=[
            *diag_trials,
            *(diagnostic_baseline_trials or ()),
        ],
        dataset_path=dataset_path,
        explicit_resolver=task_resolver,
        known_task_ids=diag_stage_known_ids,
    )
    diag_stage_expected, _ = _resolve_canonical_task_list(
        diag_list,
        diag_receipt_resolver,
        label="diagnostic_slice",
    )
    diag_stage_forbidden_list, _ = _resolve_canonical_task_list(
        holdout_list,
        diag_receipt_resolver,
        label="held_out_harbor",
    )
    diag_receipt_errors, diag_observed_ids = _validate_stage_receipt_tasks(
        "diagnostic_slice",
        diag_stage_expected,
        diag_trials,
        diag_receipt_resolver,
        role="candidate",
        forbidden_canonical_ids=set(diag_stage_forbidden_list),
    )
    if diagnostic_baseline_trials is not None:
        base_diag_errors, _ = _validate_stage_receipt_tasks(
            "diagnostic_slice",
            diag_stage_expected,
            diagnostic_baseline_trials,
            diag_receipt_resolver,
            role="baseline",
            forbidden_canonical_ids=set(diag_stage_forbidden_list),
        )
        diag_receipt_errors.extend(base_diag_errors)
    if diag_receipt_errors:
        return TwoSpeedFunnelResult(
            promoted=False,
            stopped_at_stage="diagnostic_slice",
            preflight=preflight,
            diagnostic_slice_tasks=diag_list,
            held_out_tasks=holdout_list,
            diagnostic_slice_ran=True,
            held_out_ran=False,
            diagnostic_trials=diag_trials,
            diagnostic_decision=None,
            reasons=diag_receipt_errors,
        )

    diag_ok, diag_decision, diag_reasons = _evaluate_stage_trials(
        "diagnostic_slice",
        diag_trials,
        baseline_trials=diagnostic_baseline_trials,
        gate=non_inferiority_gate,
        token_weights=token_weights,
        rate_card=rate_card,
        min_quality=min_diagnostic_quality,
        require_efficiency_promotion=require_efficiency_on_slice,
        dataset_path=dataset_path,
        task_resolver=diag_receipt_resolver,
    )
    if not diag_ok:
        return TwoSpeedFunnelResult(
            promoted=False,
            stopped_at_stage="diagnostic_slice",
            preflight=preflight,
            diagnostic_slice_tasks=diag_list,
            held_out_tasks=holdout_list,
            diagnostic_slice_ran=True,
            held_out_ran=False,
            diagnostic_trials=diag_trials,
            diagnostic_decision=diag_decision,
            reasons=diag_reasons,
        )

    if not holdout_list:
        return TwoSpeedFunnelResult(
            promoted=False,
            stopped_at_stage="held_out_harbor",
            preflight=preflight,
            diagnostic_slice_tasks=diag_list,
            held_out_tasks=holdout_list,
            diagnostic_slice_ran=True,
            held_out_ran=False,
            diagnostic_trials=diag_trials,
            diagnostic_decision=diag_decision,
            reasons=["empty_held_out_split"],
        )

    holdout_trials = _execute_task_slice(
        holdout_list,
        slice_runner=held_out_runner,
        agent_runner=agent_runner,
        task_instructions=task_instructions,
        task_contexts=task_contexts,
    )
    holdout_stage_known_ids = [
        *diag_stage_known_ids,
        *(_extract_trial_task_id(t) for t in holdout_trials if _extract_trial_task_id(t)),
    ]
    holdout_receipt_resolver = _build_two_speed_stage_resolver(
        base_resolver=resolver,
        requested_tasks=[*diag_list, *holdout_list],
        observed_trials=[
            *diag_trials,
            *(diagnostic_baseline_trials or ()),
            *holdout_trials,
            *(held_out_baseline_trials or ()),
        ],
        dataset_path=dataset_path,
        explicit_resolver=task_resolver,
        known_task_ids=holdout_stage_known_ids,
    )
    holdout_stage_expected, _ = _resolve_canonical_task_list(
        holdout_list,
        holdout_receipt_resolver,
        label="held_out_harbor",
    )
    holdout_stage_forbidden_list, _ = _resolve_canonical_task_list(
        diag_list,
        holdout_receipt_resolver,
        label="diagnostic_slice",
    )
    holdout_forbidden = set(holdout_stage_forbidden_list) | {
        r.canonical_id
        for cid in diag_observed_ids
        if (r := holdout_receipt_resolver.resolve(cid)).status == "resolved"
        and r.canonical_id
    }
    holdout_receipt_errors, _ = _validate_stage_receipt_tasks(
        "held_out_harbor",
        holdout_stage_expected,
        holdout_trials,
        holdout_receipt_resolver,
        role="candidate",
        forbidden_canonical_ids=holdout_forbidden,
    )
    if held_out_baseline_trials is not None:
        base_holdout_errors, _ = _validate_stage_receipt_tasks(
            "held_out_harbor",
            holdout_stage_expected,
            held_out_baseline_trials,
            holdout_receipt_resolver,
            role="baseline",
            forbidden_canonical_ids=holdout_forbidden,
        )
        holdout_receipt_errors.extend(base_holdout_errors)
    if holdout_receipt_errors:
        return TwoSpeedFunnelResult(
            promoted=False,
            stopped_at_stage="held_out_harbor",
            preflight=preflight,
            diagnostic_slice_tasks=diag_list,
            held_out_tasks=holdout_list,
            diagnostic_slice_ran=True,
            held_out_ran=True,
            diagnostic_trials=diag_trials,
            held_out_trials=holdout_trials,
            diagnostic_decision=diag_decision,
            held_out_decision=None,
            reasons=holdout_receipt_errors,
        )

    holdout_ok, holdout_decision, holdout_reasons = _evaluate_stage_trials(
        "held_out_harbor",
        holdout_trials,
        baseline_trials=held_out_baseline_trials,
        gate=non_inferiority_gate,
        token_weights=token_weights,
        rate_card=rate_card,
        min_quality=min_holdout_quality,
        require_efficiency_promotion=require_efficiency_on_holdout,
        dataset_path=dataset_path,
        task_resolver=holdout_receipt_resolver,
    )
    return TwoSpeedFunnelResult(
        promoted=holdout_ok,
        stopped_at_stage="completed" if holdout_ok else "held_out_harbor",
        preflight=preflight,
        diagnostic_slice_tasks=diag_list,
        held_out_tasks=holdout_list,
        diagnostic_slice_ran=True,
        held_out_ran=True,
        diagnostic_trials=diag_trials,
        held_out_trials=holdout_trials,
        diagnostic_decision=diag_decision,
        held_out_decision=holdout_decision,
        reasons=holdout_reasons,
    )


def _trial_is_infrastructure_failure(trial: TrialResult) -> bool:
    return trial_is_infrastructure_failure(trial)
