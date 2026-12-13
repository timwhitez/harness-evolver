"""Multi-attempt aggregation constrained by one canonical task identity.

The aggregation and incomplete-job recovery implementations are retained in
:mod:`bench._harbor_issue6_recovery_base`. This facade computes the globally
allowed attempt set once and makes every inherited selection path use it. A
valid but stale top-level result that has no evidence for the requested task may
recover exact attempts from per-trial result files; contradictory or ambiguous
top-level identity evidence remains fail-closed.
"""

from __future__ import annotations

from contextvars import ContextVar
import json
from pathlib import Path
from typing import Any

from bench import _harbor_issue6_recovery_base as _base

for _name, _value in vars(_base).items():
    if not (_name.startswith("__") and _name.endswith("__")):
        globals().setdefault(_name, _value)


_ALLOWED_ATTEMPT_KEYS: ContextVar[frozenset[str] | None] = ContextVar(
    "harness_evolver_allowed_harbor_attempt_keys",
    default=None,
)


def _stable_attempt_key(result: dict[str, Any]) -> str:
    return json.dumps(result, sort_keys=True, separators=(",", ":"), default=str)


def _identity_mentions_requested(result: dict[str, Any], task_id: str) -> bool:
    """Return whether raw identity evidence refers to the requested task at all.

    This predicate is intentionally broader than an accepted identity match. It
    distinguishes a completely unrelated stale top-level result (safe to ignore
    in favour of exact subdirectory evidence) from a contradictory/ambiguous
    record that mentions the requested name or path and must remain fail-closed.
    """

    requested = str(task_id or "").strip()
    if not requested:
        return False
    identity = _base._task_identity(result)
    if _base._looks_path_like(requested):
        normalized = _base._normalise_path(requested)
        tail = _base._path_tail(normalized)
        return (
            normalized in identity.paths
            or requested in identity.names
            or tail in identity.names
            or any(_base._path_tail(path) == tail for path in identity.paths)
        )
    return requested in identity.names or any(
        _base._path_tail(path) == requested for path in identity.paths
    )


def _top_level_has_rejected_requested_evidence(
    candidates: list[dict[str, Any]],
    accepted: list[dict[str, Any]],
    task_id: str,
) -> bool:
    """Reject a convenient valid subset when a sibling contradicts the task.

    A top-level object is one authoritative Harbor snapshot. If any record in
    that snapshot mentions the requested identity but is excluded by the exact
    singleton matcher, the object is internally inconsistent. Selecting only
    the accepted records would make attribution depend on filtering order and
    could hide a stale or cross-dataset result.
    """

    accepted_keys = {_stable_attempt_key(item) for item in accepted}
    return any(
        _identity_mentions_requested(item, task_id)
        and _stable_attempt_key(item) not in accepted_keys
        for item in candidates
    )


class HarborRunner(_base.HarborRunner):
    """Aggregate attempts only after exact cross-record identity validation."""

    def parse_job_dir(
        self,
        job_dir: str | Path,
        *,
        task_id: str,
        returncode: int = 0,
        stdout: str = "",
        stderr: str = "",
        wall_time: float = 0.0,
        agent_config: dict[str, Any] | None = None,
    ) -> _base.TrialResult:
        job_path = Path(job_dir)
        result_path = job_path / "result.json"
        top_level_valid = False
        top_level_status_only = False
        top_level_results_malformed = False
        top_level_candidates: list[dict[str, Any]] = []

        if result_path.exists():
            try:
                top_level = json.loads(result_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError):
                top_level = None
            if isinstance(top_level, dict):
                top_level_valid = True
                raw_results = top_level.get("trial_results")
                if raw_results is None or raw_results == []:
                    top_level_status_only = True
                elif isinstance(raw_results, list) and all(
                    isinstance(item, dict) for item in raw_results
                ):
                    top_level_candidates = [
                        item for item in raw_results if isinstance(item, dict)
                    ]
                else:
                    top_level_results_malformed = True

        force_no_match = False
        candidates: list[dict[str, Any]]
        if top_level_valid:
            if top_level_results_malformed:
                return self._malformed_trial_results_result(
                    job_path=job_path,
                    result_path=result_path,
                    task_id=task_id,
                    returncode=returncode,
                    stdout=stdout,
                    stderr=stderr,
                    wall_time=wall_time,
                    agent_config=agent_config,
                )
            if top_level_status_only:
                # A status-only result has no identity evidence to contradict.
                # Leave the context unset so the inherited parser can recover
                # one exact, unambiguous trial artifact directory.
                candidates = []
            else:
                candidates = top_level_candidates
            accepted_top_level = self._matching_trial_results(
                top_level_candidates,
                task_id,
            )
            if top_level_status_only:
                pass
            elif accepted_top_level and not _top_level_has_rejected_requested_evidence(
                top_level_candidates,
                accepted_top_level,
                task_id,
            ):
                candidates = top_level_candidates
            elif accepted_top_level or any(
                _identity_mentions_requested(item, task_id)
                for item in top_level_candidates
            ):
                # The top-level result refers to the requested identity but is
                # contradictory across fields or attempts. Never hide that
                # evidence by selecting a convenient top-level/subdirectory
                # subset.
                candidates = top_level_candidates
                force_no_match = True
            elif top_level_candidates:
                recovered = self._recover_unrelated_top_level_from_subdirs(
                    job_path=job_path,
                    result_path=result_path,
                    task_id=task_id,
                    returncode=returncode,
                    stdout=stdout,
                    stderr=stderr,
                    wall_time=wall_time,
                    agent_config=agent_config,
                )
                if recovered is not None:
                    return recovered
                candidates = top_level_candidates
                force_no_match = True
        else:
            candidates = [
                item
                for item in self._load_trial_results_from_subdirs(job_path)
                if isinstance(item, dict)
            ]

        if force_no_match:
            allowed: frozenset[str] | None = frozenset()
        elif candidates:
            allowed = frozenset(
                _stable_attempt_key(item)
                for item in self._matching_trial_results(candidates, task_id)
            )
        else:
            allowed = None

        token = _ALLOWED_ATTEMPT_KEYS.set(allowed)
        try:
            return super().parse_job_dir(
                job_path,
                task_id=task_id,
                returncode=returncode,
                stdout=stdout,
                stderr=stderr,
                wall_time=wall_time,
                agent_config=agent_config,
            )
        finally:
            _ALLOWED_ATTEMPT_KEYS.reset(token)

    def _malformed_trial_results_result(
        self,
        *,
        job_path: Path,
        result_path: Path,
        task_id: str,
        returncode: int,
        stdout: str,
        stderr: str,
        wall_time: float,
        agent_config: dict[str, Any] | None,
    ) -> _base.TrialResult:
        observed = _base._observed_task_identities(job_path)
        return _base.TrialResult(
            trial_id=job_path.name,
            task_id=task_id,
            task_domain=_base.TaskDomain.SOFTWARE_ENGINEERING,
            task_difficulty=_base.TaskDifficulty.MEDIUM,
            status=_base.TrialStatus.ERROR,
            score=0.0,
            verified=False,
            error_log=[
                _base._IDENTITY_FAILURE_MESSAGE,
                "Harbor result.json trial_results must be a list of objects",
            ],
            wall_time_seconds=wall_time,
            harbor_job_dir=str(job_path),
            harbor_stdout=stdout,
            harbor_stderr=stderr,
            metadata={
                "harbor_returncode": returncode,
                "job_result_path": str(result_path),
                "model_config": self._model_config_metadata(agent_config),
                "task_identity_match_failed": True,
                "requested_task_identity": str(task_id),
                "observed_task_identities": observed,
                "malformed_trial_results": True,
            },
        )

    def _recover_unrelated_top_level_from_subdirs(
        self,
        *,
        job_path: Path,
        result_path: Path,
        task_id: str,
        returncode: int,
        stdout: str,
        stderr: str,
        wall_time: float,
        agent_config: dict[str, Any] | None,
    ) -> _base.TrialResult | None:
        """Recover exact attempts when a valid top-level result is wholly stale."""

        trial_results = [
            item
            for item in self._load_trial_results_from_subdirs(job_path)
            if isinstance(item, dict)
        ]
        unique_all_trials, _, _ = self._deduplicate_trial_results(trial_results)
        raw_matching = self._matching_trial_results(trial_results, task_id)
        matching, dup_deduped, dup_conflicts = self._deduplicate_trial_results(
            raw_matching
        )
        if not matching:
            return None

        ordered_raw = sorted(matching, key=self._attempt_sort_key)
        status_counts = self._job_status_counts({}, unique_all_trials)
        attempts = [
            self._normalize_subdir_attempt(
                raw_attempt=raw_attempt,
                job_path=job_path,
                result_path=result_path,
                task_id=task_id,
                returncode=returncode,
                stdout=stdout,
                stderr=stderr,
                wall_time=wall_time,
                agent_config=agent_config,
                total_result_count=len(unique_all_trials),
                status_counts=status_counts,
            )
            for raw_attempt in ordered_raw
        ]

        if len(attempts) == 1 and not dup_conflicts:
            result = attempts[0]
            incomplete_reasons = self._incomplete_job_reasons(
                None,
                task_id=task_id,
                unique_all_trials=unique_all_trials,
                task_attempts=ordered_raw,
                agent_config=agent_config,
            )
            if dup_deduped > 0:
                result.metadata["duplicate_trial_results_deduplicated"] = dup_deduped
                result.metadata["attempts_observed_for_task"] = len(ordered_raw)
            if incomplete_reasons:
                result.verified = False
                if result.status != _base.TrialStatus.ERROR:
                    result.status = _base.TrialStatus.UNVERIFIED
                result.metadata["job_incomplete"] = True
                result.metadata["job_incomplete_reasons"] = incomplete_reasons
                msg = "Harbor job is incomplete: " + "; ".join(incomplete_reasons)
                if msg not in result.error_log:
                    result.error_log.append(msg)
        else:
            result = self._aggregate_attempts(
                attempts=attempts,
                raw_attempts=ordered_raw,
                job_path=job_path,
                task_id=task_id,
                result_path=result_path,
                total_result_count=len(unique_all_trials),
                status_counts=status_counts,
                returncode=returncode,
                stdout=stdout,
                stderr=stderr,
                wall_time=wall_time,
                agent_config=agent_config,
                duplicate_deduped=dup_deduped,
                duplicate_conflicts=dup_conflicts,
            )

        result.metadata.update(
            {
                "attempt_result_source": "trial_subdirs_after_unrelated_top_level",
                "top_level_job_result_present": True,
                "top_level_job_result_valid": True,
                "top_level_job_result_matched_task": False,
                "subdirectory_attempt_recovery": True,
            }
        )
        return result

    def _trial_result_matches_task(
        self,
        result: dict[str, Any],
        task_id: str,
    ) -> bool:
        allowed = _ALLOWED_ATTEMPT_KEYS.get()
        if allowed is not None:
            return _stable_attempt_key(result) in allowed
        return super()._trial_result_matches_task(result, task_id)

    def _fallback_trial_dir(self, job_path: Path, task_id: str) -> Path | None:
        """Permit directory fallback only when no result identity scope exists."""

        if _ALLOWED_ATTEMPT_KEYS.get() is not None:
            return None
        return super()._fallback_trial_dir(job_path, task_id)

    def _matching_trial_results(
        self,
        trial_results: list[dict[str, Any]],
        task_id: str,
    ) -> list[dict[str, Any]]:
        """Apply the canonical allowed-attempt context to bulk selectors too."""

        allowed = _ALLOWED_ATTEMPT_KEYS.get()
        if allowed is not None:
            return [
                result
                for result in trial_results
                if _stable_attempt_key(result) in allowed
            ]
        return super()._matching_trial_results(trial_results, task_id)
