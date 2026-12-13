"""Per-task same-model frontier and Codex change-evaluation helpers."""

from __future__ import annotations

import json
import math
import random
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from bench.worker_metrics import (
    compute_ratio_of_totals_efficiency,
    trial_verified_value,
)
from hl.attribution import FailureAttributor
from hl.evaluation_applicability import (
    COMPARABILITY_DIMENSIONS,
    compare_evaluation_applicability,
    extract_condition_observation,
    extract_harness_change_identity,
    extract_trial_observation,
    extract_updater_provenance,
    merge_condition_observations,
)
from hl.model_scope import safe_model_scope_name
from hl.task_identity import (
    DatasetTaskResolver,
    resolve_arms_scheduled_tasks,
    resolve_trial_task_identity,
)
from hl.types import (
    CandidatePromotionDecision,
    NonInferiorityGateConfig,
    PairedBootstrapInterval,
    PriceRateCard,
    PromotionClassification,
    SuiteEfficiencyMetrics,
    TokenWeightSchedule,
    trial_is_infrastructure_failure,
)

FRONTIER_SCHEMA_VERSION = 1


def frontier_path(memory_path: str | Path, campaign_id: str, model_scope: str) -> Path:
    safe_campaign = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in campaign_id)
    return (
        Path(memory_path)
        / "summaries"
        / f"{safe_campaign}_frontier_{safe_model_scope_name(model_scope)}.json"
    )


def load_frontier(path: str | Path) -> dict[str, Any]:
    frontier_file = Path(path)
    if not frontier_file.exists():
        return {
            "schema_version": FRONTIER_SCHEMA_VERSION,
            "campaign_id": "",
            "model_scope": "",
            "updated_at": "",
            "tasks": {},
            "aggregate": {},
        }
    try:
        data = json.loads(frontier_file.read_text())
    except (OSError, json.JSONDecodeError):
        return {
            "schema_version": FRONTIER_SCHEMA_VERSION,
            "campaign_id": "",
            "model_scope": "",
            "updated_at": "",
            "tasks": {},
            "aggregate": {},
        }
    return data if isinstance(data, dict) else {}


def _trial_is_verified_pass(trial: Any) -> bool:
    if trial_is_infrastructure_failure(trial):
        return False
    verified = bool(getattr(trial, "verified", False))
    if not verified:
        return False
    score = _optional_float(getattr(trial, "score", None))
    if score is None or score < 1.0 or score > 1.0:
        return False
    status = str(getattr(getattr(trial, "status", None), "value", "") or "").lower()
    if status and status != "passed":
        return False
    return True


def update_frontier(
    frontier: dict[str, Any],
    *,
    trials: list[Any],
    campaign_id: str,
    model_scope: str,
    summary_id: str,
    active_packet_id: str = "",
) -> dict[str, Any]:
    tasks = frontier.setdefault("tasks", {})
    now = datetime.now().isoformat()
    for trial in trials:
        task_id = str(getattr(trial, "task_id", "") or "")
        if not task_id:
            continue
        raw_score = _optional_float(getattr(trial, "score", 0.0))
        score = raw_score if raw_score is not None and 0.0 <= raw_score <= 1.0 else 0.0
        verified = bool(getattr(trial, "verified", False))
        status = str(getattr(getattr(trial, "status", None), "value", "") or "")
        is_infra = trial_is_infrastructure_failure(trial)
        is_verified_pass = _trial_is_verified_pass(trial)
        entry = tasks.setdefault(
            task_id,
            {
                "task_id": task_id,
                "model_scope": model_scope,
                "best_score": -1.0,
                "best_trial_id": "",
                "best_packet_id": "",
                "last_score": 0.0,
                "last_trial_id": "",
                "last_summary_id": "",
                "last_status": "",
                "attempts": 0,
                "passes": 0,
                "failures": 0,
                "infra_failures": 0,
                "regressed_after_packet": [],
                "history": [],
            },
        )
        history = entry.setdefault("history", [])
        history.append(
            {
                "summary_id": summary_id,
                "trial_id": str(getattr(trial, "trial_id", "") or ""),
                "score": score,
                "status": status,
                "verified": verified,
                "infrastructure_excluded": is_infra,
                "packet_id": active_packet_id,
                "recorded_at": now,
            }
        )
        entry["history"] = history[-10:]
        entry["updated_at"] = now

        if is_infra:
            # Preserve raw infrastructure failure record without polluting capability
            # stats or attributing an infrastructure failure as a packet regression.
            entry["infra_failures"] = int(entry.get("infra_failures") or 0) + 1
            continue

        effective_score = score if verified else 0.0
        if not is_verified_pass and effective_score >= 1.0:
            effective_score = 0.0
        previous_best = _safe_float(entry.get("best_score"), default=-1.0)
        if previous_best >= 1.0 and not is_verified_pass and active_packet_id:
            regressions = entry.setdefault("regressed_after_packet", [])
            if active_packet_id not in regressions:
                regressions.append(active_packet_id)
        entry["attempts"] = int(entry.get("attempts") or 0) + 1
        entry["passes"] = int(entry.get("passes") or 0) + (1 if is_verified_pass else 0)
        entry["failures"] = int(entry.get("failures") or 0) + (0 if is_verified_pass else 1)
        entry["last_score"] = effective_score
        entry["last_trial_id"] = str(getattr(trial, "trial_id", "") or "")
        entry["last_summary_id"] = summary_id
        entry["last_status"] = status
        if verified and effective_score > previous_best and (
            is_verified_pass or effective_score < 1.0
        ):
            entry["best_score"] = effective_score
            entry["best_trial_id"] = str(getattr(trial, "trial_id", "") or "")
            entry["best_packet_id"] = active_packet_id

    frontier["schema_version"] = FRONTIER_SCHEMA_VERSION
    frontier["campaign_id"] = campaign_id
    frontier["model_scope"] = model_scope
    frontier["updated_at"] = now
    frontier["aggregate"] = frontier_aggregate(frontier)
    return frontier


def write_frontier(path: str | Path, frontier: dict[str, Any]) -> Path:
    frontier_file = Path(path)
    frontier_file.parent.mkdir(parents=True, exist_ok=True)
    frontier_file.write_text(json.dumps(frontier, indent=2))
    return frontier_file


def _entry_has_observed_attempt(entry: Mapping[str, Any]) -> bool:
    if "attempts" in entry:
        return int(entry.get("attempts") or 0) > 0
    return _safe_float(entry.get("best_score"), default=-1.0) >= 0.0


def frontier_aggregate(frontier: dict[str, Any]) -> dict[str, Any]:
    tasks = frontier.get("tasks") if isinstance(frontier, dict) else {}
    if not isinstance(tasks, dict):
        tasks = {}
    observed_entries = [
        entry
        for entry in tasks.values()
        if isinstance(entry, Mapping) and _entry_has_observed_attempt(entry)
    ]
    infra_only_count = sum(
        1
        for entry in tasks.values()
        if isinstance(entry, Mapping) and not _entry_has_observed_attempt(entry)
    )
    total = len(observed_entries)
    solved = sum(
        1 for entry in observed_entries if _safe_float(entry.get("best_score")) >= 1.0
    )
    regressed = sum(
        1
        for entry in observed_entries
        if entry.get("regressed_after_packet")
    )
    volatile = sum(
        1
        for entry in observed_entries
        if int(entry.get("passes") or 0) > 0 and int(entry.get("failures") or 0) > 0
    )
    return {
        "tasks": total,
        "solved_tasks": solved,
        "frontier_score": round(
            sum(max(0.0, _safe_float(entry.get("best_score"))) for entry in observed_entries)
            / total,
            4,
        )
        if total
        else 0.0,
        "regressed_tasks": regressed,
        "volatile_tasks": volatile,
        "infra_only_tasks": infra_only_count,
    }


def frontier_summary(frontier: dict[str, Any], *, max_tasks: int = 20) -> dict[str, Any]:
    """Return same-model frontier evidence without task-count truncation.

    ``max_tasks`` is retained for compatibility with older callers, but it is
    audit metadata only. Same-model frontier context feeds Codex update and
    campaign decisions, so a task-count value must not truncate the evidence
    available to master, sub-agent, validation/regression, or Worker loops.
    """
    _ = max_tasks
    tasks = frontier.get("tasks") if isinstance(frontier, dict) else {}
    if not isinstance(tasks, dict):
        tasks = {}
    entries = list(tasks.values())
    unstable = [
        entry
        for entry in entries
        if int(entry.get("passes") or 0) > 0 and int(entry.get("failures") or 0) > 0
    ]
    regressed = [entry for entry in entries if entry.get("regressed_after_packet")]
    recent = sorted(
        entries,
        key=lambda entry: str(entry.get("updated_at") or ""),
        reverse=True,
    )
    return {
        "schema_version": frontier.get("schema_version", FRONTIER_SCHEMA_VERSION),
        "campaign_id": frontier.get("campaign_id", ""),
        "model_scope": frontier.get("model_scope", ""),
        "updated_at": frontier.get("updated_at", ""),
        "aggregate": frontier.get("aggregate") or frontier_aggregate(frontier),
        "max_tasks_audit_only": max_tasks,
        "max_tasks_stop_condition": False,
        "max_tasks_truncates_frontier_evidence": False,
        "recent_tasks": [_task_summary(entry) for entry in recent],
        "volatile_tasks": [_task_summary(entry) for entry in unstable],
        "regressed_tasks": [_task_summary(entry) for entry in regressed],
    }


def evaluate_change_manifest(
    *,
    manifest: dict[str, Any],
    trials: list[Any],
    frontier_before: dict[str, Any],
    summary_id: str,
    baseline_trials: Sequence[Any] | None = None,
    non_inferiority_gate: NonInferiorityGateConfig | None = None,
    token_weights: (
        TokenWeightSchedule | Mapping[str, Any] | tuple[float, float, float] | None
    ) = None,
    rate_card: PriceRateCard | Mapping[str, Any] | tuple[float, float, float] | None = None,
    strict_verified_flag: bool = True,
    dataset_path: str | Path | None = None,
    task_resolver: DatasetTaskResolver | None = None,
) -> dict[str, Any]:
    tasks_before = frontier_before.get("tasks") if isinstance(frontier_before, dict) else {}
    if not isinstance(tasks_before, dict):
        tasks_before = {}
    prediction = manifest.get("prediction") if isinstance(manifest, dict) else {}
    if not isinstance(prediction, dict):
        prediction = {}
    expected_classes = [
        str(item).lower()
        for item in prediction.get("expected_fixed_task_classes", [])
        if str(item).strip()
    ]
    risk_classes = [
        str(item).lower()
        for item in prediction.get("risk_task_classes", [])
        if str(item).strip()
    ]

    flipped_pass: list[str] = []
    flipped_fail: list[str] = []
    unchanged_fail: list[str] = []
    unchanged_pass: list[str] = []
    baseline_unavailable_pass: list[str] = []
    baseline_unavailable_fail: list[str] = []
    hits: list[dict[str, Any]] = []
    misses: list[dict[str, Any]] = []
    evaluated: list[dict[str, Any]] = []
    infra_excluded_tasks: list[str] = []

    for trial in trials:
        task_id = str(getattr(trial, "task_id", "") or "")
        if not task_id:
            continue
        if trial_is_infrastructure_failure(trial):
            infra_excluded_tasks.append(task_id)
            continue
        current_score = _safe_float(getattr(trial, "score", 0.0))
        raw_before = tasks_before.get(task_id)
        if isinstance(raw_before, dict) and raw_before:
            prev_last = _optional_float(raw_before.get("last_score"))
            prev_best = _optional_float(raw_before.get("best_score"))
            if prev_last is None or prev_best is None:
                baseline_available = False
                baseline_status = "unavailable"
                baseline_reason = "incomplete_before_entry"
                previous_score = None
                previous_best = None
            elif not _entry_has_observed_attempt(raw_before):
                baseline_available = False
                baseline_status = "unavailable"
                baseline_reason = "infra_only_before_entry"
                previous_score = None
                previous_best = None
            else:
                baseline_available = True
                baseline_status = "observed"
                baseline_reason = ""
                previous_score = prev_last
                previous_best = prev_best
        else:
            baseline_available = False
            baseline_status = "unavailable"
            baseline_reason = (
                "missing_before_frontier"
                if not tasks_before
                else "missing_before_task"
            )
            previous_score = None
            previous_best = None
        current_passed = _trial_is_verified_pass(trial)
        labels = _trial_labels(trial)
        expected_matched_classes = _matched_classes(labels, expected_classes)
        risk_matched_classes = _matched_classes(labels, risk_classes)
        expected_match = bool(expected_matched_classes)
        risk_match = bool(risk_matched_classes)

        if not baseline_available:
            if current_passed:
                baseline_unavailable_pass.append(task_id)
                if expected_match:
                    hits.append(
                        _prediction_event(
                            task_id,
                            "baseline_unavailable_pass",
                            labels,
                            "baseline unavailable; expected improvement passed",
                            matched_classes=expected_matched_classes,
                            baseline_status=baseline_status,
                            baseline_reason=baseline_reason,
                        )
                    )
            else:
                baseline_unavailable_fail.append(task_id)
                if expected_match:
                    misses.append(
                        _prediction_event(
                            task_id,
                            "baseline_unavailable_fail",
                            labels,
                            "baseline unavailable; expected fix missed",
                            matched_classes=expected_matched_classes,
                            baseline_status=baseline_status,
                            baseline_reason=baseline_reason,
                        )
                    )
        else:
            assert previous_score is not None and previous_best is not None
            previous_passed = previous_score >= 1.0 or previous_best >= 1.0
            if not previous_passed and current_passed:
                flipped_pass.append(task_id)
                if expected_match:
                    hits.append(
                        _prediction_event(
                            task_id,
                            "flipped_pass",
                            labels,
                            "expected improvement",
                            matched_classes=expected_matched_classes,
                            baseline_status=baseline_status,
                        )
                    )
            elif previous_passed and not current_passed:
                flipped_fail.append(task_id)
                if risk_match:
                    hits.append(
                        _prediction_event(
                            task_id,
                            "flipped_fail",
                            labels,
                            "declared risk",
                            matched_classes=risk_matched_classes,
                            baseline_status=baseline_status,
                        )
                    )
                else:
                    misses.append(
                        _prediction_event(
                            task_id,
                            "flipped_fail",
                            labels,
                            "unexpected regression",
                            baseline_status=baseline_status,
                        )
                    )
            elif not current_passed:
                unchanged_fail.append(task_id)
                if expected_match:
                    misses.append(
                        _prediction_event(
                            task_id,
                            "unchanged_fail",
                            labels,
                            "expected fix missed",
                            matched_classes=expected_matched_classes,
                            baseline_status=baseline_status,
                        )
                    )
            else:
                unchanged_pass.append(task_id)

        evaluated.append(
            {
                "task_id": task_id,
                "baseline_status": baseline_status,
                "baseline_reason": baseline_reason,
                "previous_last_score": previous_score,
                "previous_best_score": previous_best,
                "current_score": current_score,
                "labels": labels,
                "expected_match": expected_match,
                "risk_match": risk_match,
                "expected_matched_classes": expected_matched_classes,
                "risk_matched_classes": risk_matched_classes,
            }
        )

    hit_count = len(hits)
    miss_count = len(misses)
    if not expected_classes:
        outcome = "insufficient_prediction"
    elif not evaluated:
        outcome = "insufficient_evidence"
    elif miss_count > hit_count:
        outcome = "prediction_missed"
    elif hit_count > 0 and miss_count == 0:
        outcome = "prediction_supported"
    else:
        outcome = "mixed"
    trial_observations = [extract_trial_observation(trial) for trial in trials]
    if isinstance(manifest, dict) and manifest.get("comparability_conditions"):
        trial_observations.append(extract_condition_observation(manifest))
    merged_conditions = merge_condition_observations(trial_observations)
    updater_provenance = extract_updater_provenance(manifest if isinstance(manifest, dict) else None)
    harness_change_identity = extract_harness_change_identity(manifest if isinstance(manifest, dict) else None)
    result: dict[str, Any] = {
        "schema_version": 2,
        "packet_id": str(manifest.get("packet_id") or ""),
        "summary_id": summary_id,
        "evaluated_at": datetime.now().isoformat(),
        "prediction": prediction,
        "evaluated_trials": evaluated,
        "infra_excluded_tasks": infra_excluded_tasks,
        "flipped_pass": flipped_pass,
        "flipped_fail": flipped_fail,
        "unchanged_fail": unchanged_fail,
        "unchanged_pass": unchanged_pass,
        "baseline_unavailable_pass": baseline_unavailable_pass,
        "baseline_unavailable_fail": baseline_unavailable_fail,
        "prediction_hits": hits,
        "prediction_misses": misses,
        "hit_count": hit_count,
        "miss_count": miss_count,
        "outcome": outcome,
        "rollback_recommended": bool(miss_count > hit_count and miss_count > 0),
    }
    if merged_conditions.get("conditions"):
        result["comparability_conditions"] = merged_conditions["conditions"]
        result["comparability_status"] = merged_conditions
    if updater_provenance:
        result["updater_provenance"] = updater_provenance
    if harness_change_identity:
        result["harness_change_identity"] = harness_change_identity
    if baseline_trials is not None:
        promotion = evaluate_candidate_promotion(
            baseline_trials=baseline_trials,
            candidate_trials=trials,
            gate=non_inferiority_gate,
            token_weights=token_weights,
            rate_card=rate_card,
            strict_verified_flag=strict_verified_flag,
            dataset_path=dataset_path,
            task_resolver=task_resolver,
        )
        result["efficiency_promotion"] = promotion.model_dump(mode="json")
        if promotion.classification == PromotionClassification.REJECTED_QUALITY_REGRESSION:
            result["rollback_recommended"] = True
    return result


def _trial_labels(trial: Any) -> list[str]:
    metadata = getattr(trial, "metadata", {}) or {}
    task_metadata = metadata.get("task_metadata") if isinstance(metadata, dict) else {}
    if not isinstance(task_metadata, dict):
        task_metadata = {}
    try:
        attribution = FailureAttributor().analyze(trial)
        failure_category = attribution.failure_category
        components = attribution.affected_components
    except Exception:
        failure_category = ""
        components = []
    labels = [
        str(getattr(trial, "task_id", "") or ""),
        str(getattr(getattr(trial, "task_domain", None), "value", "") or ""),
        str(getattr(getattr(trial, "task_difficulty", None), "value", "") or ""),
        str(getattr(getattr(trial, "status", None), "value", "") or ""),
        str(task_metadata.get("task_type") or ""),
        str(metadata.get("timeout_phase") or "") if isinstance(metadata, dict) else "",
        failure_category,
        *[str(component) for component in components],
        *[str(tag) for tag in task_metadata.get("tags", []) if str(tag).strip()],
    ]
    return [label.lower() for label in labels if label]


def _matched_classes(labels: list[str], classes: list[str]) -> list[str]:
    if not classes:
        return []
    matched: list[str] = []
    for expected in classes:
        if any(_class_matches_label(expected, label) for label in labels):
            matched.append(expected)
    return matched


def _class_matches_label(expected: str, label: str) -> bool:
    if expected in label or label in expected:
        return True
    normalized_expected = _normalize_match_text(expected)
    normalized_label = _normalize_match_text(label)
    if not normalized_expected or not normalized_label:
        return False
    if normalized_expected in normalized_label or normalized_label in normalized_expected:
        return True
    compact_expected = normalized_expected.replace(" ", "")
    compact_label = normalized_label.replace(" ", "")
    return bool(
        compact_expected
        and compact_label
        and (compact_expected in compact_label or compact_label in compact_expected)
    )


def _normalize_match_text(value: str) -> str:
    return " ".join(
        "".join(char.lower() if char.isalnum() else " " for char in value).split()
    )


def _matches_any(labels: list[str], classes: list[str]) -> bool:
    return bool(_matched_classes(labels, classes))


def _prediction_event(
    task_id: str,
    event: str,
    labels: list[str],
    reason: str,
    *,
    matched_classes: list[str] | None = None,
    baseline_status: str = "",
    baseline_reason: str = "",
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "task_id": task_id,
        "event": event,
        "labels": labels[:12],
        "reason": reason,
    }
    if matched_classes:
        result["matched_classes"] = matched_classes[:8]
    if baseline_status:
        result["baseline_status"] = baseline_status
    if baseline_reason:
        result["baseline_reason"] = baseline_reason
    return result


def _task_summary(entry: dict[str, Any]) -> dict[str, Any]:
    return {
        "task_id": entry.get("task_id", ""),
        "best_score": _safe_float(entry.get("best_score")),
        "best_trial_id": entry.get("best_trial_id", ""),
        "best_packet_id": entry.get("best_packet_id", ""),
        "last_score": _safe_float(entry.get("last_score")),
        "last_trial_id": entry.get("last_trial_id", ""),
        "last_summary_id": entry.get("last_summary_id", ""),
        "attempts": int(entry.get("attempts") or 0),
        "passes": int(entry.get("passes") or 0),
        "failures": int(entry.get("failures") or 0),
        "regressed_after_packet": list(entry.get("regressed_after_packet") or []),
    }


def _optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(parsed) else parsed


def _safe_float(value: Any, *, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default

def _quantile_sorted(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = q * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_values[lo]
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def _pair_scheduled_trials(
    baseline_trials: Sequence[Any],
    candidate_trials: Sequence[Any],
    *,
    exclude_finalized_infrastructure: bool = True,
    dataset_path: str | Path | None = None,
    task_resolver: DatasetTaskResolver | None = None,
) -> tuple[list[tuple[str, Any, Any]], list[Any], list[Any], list[str]]:
    base_sched = [
        t for t in baseline_trials
        if not (exclude_finalized_infrastructure and trial_is_infrastructure_failure(t))
    ]
    cand_sched = [
        t for t in candidate_trials
        if not (exclude_finalized_infrastructure and trial_is_infrastructure_failure(t))
    ]
    arm_maps, arm_errors = resolve_arms_scheduled_tasks(
        [base_sched, cand_sched],
        dataset_path=dataset_path,
        task_resolver=task_resolver,
    )
    base_by_task, cand_by_task = arm_maps[0], arm_maps[1]
    reasons: list[str] = [
        *[f"baseline_{err}" for err in arm_errors[0]],
        *[f"candidate_{err}" for err in arm_errors[1]],
    ]
    missing_in_cand = sorted(set(base_by_task) - set(cand_by_task))
    missing_in_base = sorted(set(cand_by_task) - set(base_by_task))
    if missing_in_cand:
        joined_cand = ','.join(missing_in_cand[:10])
        reasons.append(f"missing_in_candidate:{joined_cand}")
    if missing_in_base:
        joined_base = ','.join(missing_in_base[:10])
        reasons.append(f"missing_in_baseline:{joined_base}")

    if reasons:
        return [], base_sched, cand_sched, reasons

    paired = [
        (tid, base_by_task[tid], cand_by_task[tid])
        for tid in sorted(base_by_task)
    ]
    return paired, base_sched, cand_sched, []


def paired_task_bootstrap_ci(
    baseline_trials: Sequence[Any],
    candidate_trials: Sequence[Any],
    *,
    confidence_level: float = 0.95,
    bootstrap_resamples: int = 2000,
    seed: int = 0,
    strict_verified_flag: bool = True,
    exclude_finalized_infrastructure: bool = True,
    dataset_path: str | Path | None = None,
    task_resolver: DatasetTaskResolver | None = None,
) -> PairedBootstrapInterval:
    """Compute deterministic paired task-bootstrap CI for quality delta Q(h_1) - Q(h_0)."""
    if not (0.0 < confidence_level < 1.0):
        raise ValueError("confidence_level must be strictly between 0 and 1")
    if bootstrap_resamples < 100:
        raise ValueError("bootstrap_resamples must be >= 100")
    paired, _, _, reasons = _pair_scheduled_trials(
        baseline_trials,
        candidate_trials,
        exclude_finalized_infrastructure=exclude_finalized_infrastructure,
        dataset_path=dataset_path,
        task_resolver=task_resolver,
    )
    if reasons or not paired:
        detail = "; ".join(reasons or ["empty_paired_set"])
        raise ValueError(f"Cannot compute paired task bootstrap CI: {detail}")

    diffs = [
        trial_verified_value(cand_t, strict_verified_flag=strict_verified_flag)
        - trial_verified_value(base_t, strict_verified_flag=strict_verified_flag)
        for _, base_t, cand_t in paired
    ]
    n = len(diffs)
    point = sum(diffs) / n
    if all(d == diffs[0] for d in diffs):
        return PairedBootstrapInterval(
            point_estimate=point,
            ci_lower=point,
            ci_upper=point,
            confidence_level=confidence_level,
            resamples=bootstrap_resamples,
            seed=seed,
            paired_tasks=n,
        )

    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(bootstrap_resamples):
        sample_sum = 0.0
        for _ in range(n):
            sample_sum += diffs[rng.randrange(n)]
        means.append(sample_sum / n)
    means.sort()
    alpha = 1.0 - confidence_level
    ci_lower = _quantile_sorted(means, alpha / 2.0)
    ci_upper = _quantile_sorted(means, 1.0 - alpha / 2.0)
    return PairedBootstrapInterval(
        point_estimate=point,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        confidence_level=confidence_level,
        resamples=bootstrap_resamples,
        seed=seed,
        paired_tasks=n,
    )


def _select_cost_and_efficiency(
    baseline_metrics: SuiteEfficiencyMetrics,
    candidate_metrics: SuiteEfficiencyMetrics,
    requested_metric: str,
) -> tuple[str | None, float | None, float | None, float | None, float | None, str]:
    order = (
        ("price_weighted_cost", "weighted_tokens", "exclusive_tokens")
        if requested_metric == "auto"
        else (requested_metric,)
    )
    last_reason = f"unsupported_cost_metric:{requested_metric}"
    for choice in order:
        if choice == "price_weighted_cost":
            if (
                baseline_metrics.price_weighted_cost is not None
                and candidate_metrics.price_weighted_cost is not None
                and baseline_metrics.price_weighted_cost > 0.0
                and candidate_metrics.price_weighted_cost > 0.0
            ):
                return (
                    "price_weighted_cost",
                    baseline_metrics.price_weighted_cost,
                    candidate_metrics.price_weighted_cost,
                    baseline_metrics.eta_cost,
                    candidate_metrics.eta_cost,
                    "",
                )
            last_reason = (
                f"price_weighted_cost_unavailable("
                f"baseline={baseline_metrics.cost_accounting_status},"
                f"candidate={candidate_metrics.cost_accounting_status})"
            )
        elif choice == "weighted_tokens":
            if (
                baseline_metrics.weighted_token_cost is not None
                and candidate_metrics.weighted_token_cost is not None
                and baseline_metrics.weighted_token_cost > 0.0
                and candidate_metrics.weighted_token_cost > 0.0
            ):
                return (
                    "weighted_tokens",
                    baseline_metrics.weighted_token_cost,
                    candidate_metrics.weighted_token_cost,
                    baseline_metrics.eta_tau,
                    candidate_metrics.eta_tau,
                    "",
                )
            last_reason = (
                f"weighted_tokens_unavailable("
                f"baseline={baseline_metrics.tau_accounting_status},"
                f"candidate={candidate_metrics.tau_accounting_status})"
            )
        elif choice == "exclusive_tokens":
            base_ex = baseline_metrics.exact_exclusive_tokens
            cand_ex = candidate_metrics.exact_exclusive_tokens
            if (
                base_ex is not None
                and cand_ex is not None
                and base_ex.get("total_tokens", 0) > 0
                and cand_ex.get("total_tokens", 0) > 0
            ):
                b_tok = float(base_ex["total_tokens"])
                c_tok = float(cand_ex["total_tokens"])
                return (
                    "exclusive_tokens",
                    b_tok,
                    c_tok,
                    baseline_metrics.verified_value_total / b_tok,
                    candidate_metrics.verified_value_total / c_tok,
                    "",
                )
            last_reason = (
                f"exclusive_tokens_unavailable("
                f"baseline={baseline_metrics.cache_breakdown_status},"
                f"candidate={candidate_metrics.cache_breakdown_status})"
            )
    return None, None, None, None, None, last_reason


def _trial_has_model_identity_conflict(trial: Any) -> bool:
    meta = (
        trial.get("metadata")
        if isinstance(trial, Mapping)
        else getattr(trial, "metadata", None)
    )
    if isinstance(meta, Mapping) and bool(meta.get("model_identity_conflict")):
        return True
    model_used = (
        str(trial.get("model_used") or "")
        if isinstance(trial, Mapping)
        else str(getattr(trial, "model_used", "") or "")
    ).strip().lower()
    return model_used == "multiple"


def _check_promotion_comparability(
    baseline_trials: Sequence[Any],
    candidate_trials: Sequence[Any],
    *,
    task_resolver: DatasetTaskResolver | None = None,
    paired_trials: Sequence[tuple[str, Any, Any]] | None = None,
) -> list[str]:
    """Verify baseline vs candidate arms have no conflicting comparability dimensions.

    Reuses ``evaluation_applicability`` across ``worker_config``, ``task_split``,
    ``evaluator``, and ``tool_env_interface`` so model swaps, model conflicts,
    or changed evaluation conditions are never credited as harness efficiency gains.
    """
    reasons: list[str] = []
    if any(_trial_has_model_identity_conflict(t) for t in baseline_trials):
        reasons.append("baseline_model_identity_conflict")
    if any(_trial_has_model_identity_conflict(t) for t in candidate_trials):
        reasons.append("candidate_model_identity_conflict")

    base_obs = [extract_trial_observation(t) for t in baseline_trials]
    cand_obs = [extract_trial_observation(t) for t in candidate_trials]
    base_merged = merge_condition_observations(base_obs)
    cand_merged = merge_condition_observations(cand_obs)

    for reason in base_merged.get("reasons") or []:
        if str(reason).startswith("conflicting_"):
            reasons.append(f"baseline_{reason}")
    for reason in cand_merged.get("reasons") or []:
        if str(reason).startswith("conflicting_"):
            reasons.append(f"candidate_{reason}")

    comparison = compare_evaluation_applicability(base_merged, cand_merged)
    for dim in comparison.get("mismatched_dimensions") or []:
        reasons.append(f"incomparable_{dim}")

    # Reject one-sided missing critical evaluation dimensions (e.g., baseline
    # specifies model/split/evaluator/env while candidate omits it, or vice versa).
    base_conds = base_merged.get("conditions") or {}
    cand_conds = cand_merged.get("conditions") or {}
    for dim in ("worker_config", "task_split", "evaluator", "tool_env_interface"):
        b_known = bool(base_conds.get(dim))
        c_known = bool(cand_conds.get(dim))
        if b_known != c_known and f"incomparable_{dim}" not in reasons:
            reasons.append(f"incomparable_{dim}:one_sided_missing")

    # Also catch explicit model/provider conflicts when one or both sides only
    # recorded a partial worker identity (e.g., model_used without provider),
    # mixed models within a single arm, or swapped models across matched task pairs.
    def _single_obs_worker_hints(obs: Mapping[str, Any]) -> dict[str, str]:
        hints: dict[str, str] = {}
        values = obs.get("values") if isinstance(obs.get("values"), Mapping) else obs.get("conditions")
        wc = (values or {}).get("worker_config") if isinstance(values, Mapping) else None
        if isinstance(wc, Mapping) and isinstance(wc.get("config"), Mapping):
            for k, v in wc["config"].items():
                if v:
                    hints[str(k)] = str(v)
        for k, v in (obs.get("partial_worker") or {}).items():
            if v and str(k) not in hints:
                hints[str(k)] = str(v)
        return hints

    def _arm_worker_hints(
        merged: Mapping[str, Any],
        obs_list: list[dict[str, Any]],
    ) -> dict[str, set[str]]:
        hints: dict[str, set[str]] = {}
        wc = (merged.get("conditions") or {}).get("worker_config")
        if isinstance(wc, Mapping) and isinstance(wc.get("config"), Mapping):
            for k, v in wc["config"].items():
                if v:
                    hints.setdefault(str(k), set()).add(str(v))
        for obs in obs_list:
            for k, v in _single_obs_worker_hints(obs).items():
                hints.setdefault(k, set()).add(v)
        return hints

    b_hints = _arm_worker_hints(base_merged, base_obs)
    c_hints = _arm_worker_hints(cand_merged, cand_obs)
    for key, vals in sorted(b_hints.items()):
        if len(vals) > 1:
            reasons.append(f"baseline_conflicting_worker_config:{key}")
    for key, vals in sorted(c_hints.items()):
        if len(vals) > 1:
            reasons.append(f"candidate_conflicting_worker_config:{key}")
    if "incomparable_worker_config" not in reasons:
        for key in sorted(set(b_hints) | set(c_hints)):
            if b_hints.get(key) != c_hints.get(key):
                reasons.append(f"incomparable_worker_config:{key}")
                break

    # Verify per-task paired comparability (including one-sided missing
    # dimensions and worker parameter diffs) using canonical task IDs so
    # models or evaluation conditions swapped across tasks cannot pass.
    base_by_task: dict[str, list[dict[str, Any]]] = {}
    cand_by_task: dict[str, list[dict[str, Any]]] = {}
    if paired_trials is not None:
        base_obs_by_id = {id(t): obs for t, obs in zip(baseline_trials, base_obs)}
        cand_obs_by_id = {id(t): obs for t, obs in zip(candidate_trials, cand_obs)}
        for tid, bt, ct in paired_trials:
            if not tid:
                continue
            b_ob = base_obs_by_id.get(id(bt))
            if b_ob is None:
                b_ob = extract_trial_observation(bt)
            c_ob = cand_obs_by_id.get(id(ct))
            if c_ob is None:
                c_ob = extract_trial_observation(ct)
            base_by_task.setdefault(tid, []).append(b_ob)
            cand_by_task.setdefault(tid, []).append(c_ob)
    else:
        effective_task_resolver = (
            task_resolver
            if task_resolver is not None
            else DatasetTaskResolver.from_dataset_path(None)
        )

        def _canonical_tid(trial: Any) -> str:
            resolved = resolve_trial_task_identity(trial, effective_task_resolver)
            if resolved.status == "resolved" and resolved.canonical_id:
                return resolved.canonical_id
            return (
                str(trial.get("task_id") or "")
                if isinstance(trial, Mapping)
                else str(getattr(trial, "task_id", "") or "")
            ).strip()

        for trial, obs in zip(baseline_trials, base_obs):
            tid = _canonical_tid(trial)
            if tid:
                base_by_task.setdefault(tid, []).append(obs)
        for trial, obs in zip(candidate_trials, cand_obs):
            tid = _canonical_tid(trial)
            if tid:
                cand_by_task.setdefault(tid, []).append(obs)
    for tid in sorted(set(base_by_task) & set(cand_by_task)):
        tb_merged = merge_condition_observations(base_by_task[tid])
        tc_merged = merge_condition_observations(cand_by_task[tid])
        pair_cmp = compare_evaluation_applicability(tb_merged, tc_merged)
        for dim in pair_cmp.get("mismatched_dimensions") or []:
            reasons.append(f"incomparable_{dim}")
        tb_conds = tb_merged.get("conditions") or {}
        tc_conds = tc_merged.get("conditions") or {}
        for dim in ("worker_config", "task_split", "evaluator", "tool_env_interface"):
            if bool(tb_conds.get(dim)) != bool(tc_conds.get(dim)):
                reasons.append(f"incomparable_{dim}:one_sided_missing")
        tb_hints = _arm_worker_hints(tb_merged, base_by_task[tid])
        tc_hints = _arm_worker_hints(tc_merged, cand_by_task[tid])
        for key in sorted(set(tb_hints) | set(tc_hints)):
            if tb_hints.get(key) != tc_hints.get(key):
                reasons.append(f"incomparable_worker_config:{key}")
                break

    return sorted(set(reasons))


def evaluate_candidate_promotion(
    baseline_trials: Sequence[Any],
    candidate_trials: Sequence[Any],
    *,
    gate: NonInferiorityGateConfig | None = None,
    epsilon: float | None = None,
    token_weights: (
        TokenWeightSchedule | Mapping[str, Any] | tuple[float, float, float] | None
    ) = None,
    rate_card: PriceRateCard | Mapping[str, Any] | tuple[float, float, float] | None = None,
    confidence_level: float | None = None,
    bootstrap_resamples: int | None = None,
    seed: int | None = None,
    cost_metric: str | None = None,
    strict_verified_flag: bool = True,
    exclude_finalized_infrastructure: bool = True,
    dataset_path: str | Path | None = None,
    task_resolver: DatasetTaskResolver | None = None,
) -> CandidatePromotionDecision:
    """Evaluate candidate promotion under Ratio-of-Totals efficiency and non-inferiority gate.

    * Rejects survivor-bias candidates whose paired quality delta or paired
      task-bootstrap CI lower bound violates ``Q(h_1) >= Q(h_0) - epsilon``.
    * Classifies candidates with higher quality AND higher cost separately as
      ``cost_quality_tradeoff`` rather than silent efficiency promotions.
    * Promotes as ``promoted_efficiency`` only when non-inferiority holds and
      the candidate achieves either lower cost with higher Ratio-of-Totals
      efficiency, or better quality at non-higher cost.
    """
    cfg = gate.model_copy() if gate is not None else NonInferiorityGateConfig()
    if epsilon is not None:
        cfg = cfg.model_copy(update={"epsilon": epsilon})
    if confidence_level is not None:
        cfg = cfg.model_copy(update={"confidence_level": confidence_level})
    if bootstrap_resamples is not None:
        cfg = cfg.model_copy(update={"bootstrap_resamples": bootstrap_resamples})
    if seed is not None:
        cfg = cfg.model_copy(update={"seed": seed})
    if cost_metric is not None:
        cfg = cfg.model_copy(update={"cost_metric": cost_metric})

    base_metrics = compute_ratio_of_totals_efficiency(
        baseline_trials,
        token_weights=token_weights,
        rate_card=rate_card,
        strict_verified_flag=strict_verified_flag,
        exclude_finalized_infrastructure=exclude_finalized_infrastructure,
    )
    cand_metrics = compute_ratio_of_totals_efficiency(
        candidate_trials,
        token_weights=token_weights,
        rate_card=rate_card,
        strict_verified_flag=strict_verified_flag,
        exclude_finalized_infrastructure=exclude_finalized_infrastructure,
    )

    paired, base_sched, cand_sched, pair_reasons = _pair_scheduled_trials(
        baseline_trials,
        candidate_trials,
        exclude_finalized_infrastructure=exclude_finalized_infrastructure,
        dataset_path=dataset_path,
        task_resolver=task_resolver,
    )
    if pair_reasons or not paired:
        return CandidatePromotionDecision(
            promoted=False,
            classification=PromotionClassification.INSUFFICIENT_EVIDENCE,
            non_inferiority_passed=False,
            epsilon=cfg.epsilon,
            paired_tasks=0,
            baseline_quality=base_metrics.suite_quality,
            candidate_quality=cand_metrics.suite_quality,
            quality_delta=cand_metrics.suite_quality - base_metrics.suite_quality,
            baseline_metrics=base_metrics,
            candidate_metrics=cand_metrics,
            reasons=pair_reasons or ["no_scheduled_paired_tasks"],
        )

    effective_resolver = (
        task_resolver
        if task_resolver is not None
        else DatasetTaskResolver.from_dataset_path(dataset_path)
    )
    comparability_reasons = _check_promotion_comparability(
        base_sched,
        cand_sched,
        task_resolver=effective_resolver,
        paired_trials=paired,
    )
    if comparability_reasons:
        return CandidatePromotionDecision(
            promoted=False,
            classification=PromotionClassification.INSUFFICIENT_EVIDENCE,
            non_inferiority_passed=False,
            epsilon=cfg.epsilon,
            paired_tasks=len(paired),
            baseline_quality=base_metrics.suite_quality,
            candidate_quality=cand_metrics.suite_quality,
            quality_delta=cand_metrics.suite_quality - base_metrics.suite_quality,
            baseline_metrics=base_metrics,
            candidate_metrics=cand_metrics,
            reasons=comparability_reasons,
        )

    ci = paired_task_bootstrap_ci(
        baseline_trials,
        candidate_trials,
        confidence_level=cfg.confidence_level,
        bootstrap_resamples=cfg.bootstrap_resamples,
        seed=cfg.seed,
        strict_verified_flag=strict_verified_flag,
        exclude_finalized_infrastructure=exclude_finalized_infrastructure,
        dataset_path=dataset_path,
        task_resolver=task_resolver,
    )
    quality_delta = ci.point_estimate
    tol = 1e-12
    non_inferiority_passed = (
        quality_delta >= -cfg.epsilon - tol
        and ci.ci_lower >= -cfg.epsilon - tol
    )

    metric_used, base_cost, cand_cost, base_eff, cand_eff, cost_err = _select_cost_and_efficiency(
        base_metrics,
        cand_metrics,
        cfg.cost_metric,
    )
    cost_delta = (
        (cand_cost - base_cost)
        if (base_cost is not None and cand_cost is not None)
        else None
    )
    eff_ratio = (
        (cand_eff / base_eff)
        if (base_eff is not None and cand_eff is not None and base_eff > 0.0)
        else None
    )

    if not non_inferiority_passed:
        reasons = [
            f"non_inferiority_gate_failed:delta_q={quality_delta:.4f},ci_lower={ci.ci_lower:.4f},limit={-cfg.epsilon:.4f}"
        ]
        if cost_delta is not None and cost_delta < 0.0:
            reasons.append("survivor_bias_guard:lower_cost_rejected_due_to_quality_drop")
        return CandidatePromotionDecision(
            promoted=False,
            classification=PromotionClassification.REJECTED_QUALITY_REGRESSION,
            non_inferiority_passed=False,
            epsilon=cfg.epsilon,
            cost_metric_used=metric_used,
            paired_tasks=len(paired),
            baseline_quality=base_metrics.suite_quality,
            candidate_quality=cand_metrics.suite_quality,
            quality_delta=quality_delta,
            quality_bootstrap_ci=ci,
            baseline_cost=base_cost,
            candidate_cost=cand_cost,
            cost_delta=cost_delta,
            baseline_efficiency=base_eff,
            candidate_efficiency=cand_eff,
            efficiency_ratio=eff_ratio,
            baseline_metrics=base_metrics,
            candidate_metrics=cand_metrics,
            reasons=reasons,
        )

    if metric_used is None or base_cost is None or cand_cost is None:
        return CandidatePromotionDecision(
            promoted=False,
            classification=PromotionClassification.INSUFFICIENT_EVIDENCE,
            non_inferiority_passed=True,
            epsilon=cfg.epsilon,
            cost_metric_used=None,
            paired_tasks=len(paired),
            baseline_quality=base_metrics.suite_quality,
            candidate_quality=cand_metrics.suite_quality,
            quality_delta=quality_delta,
            quality_bootstrap_ci=ci,
            baseline_metrics=base_metrics,
            candidate_metrics=cand_metrics,
            reasons=[cost_err or "cost_accounting_unavailable"],
        )

    assert cost_delta is not None
    if cfg.min_tradeoff_quality_gain is not None:
        significant_quality_gain = (
            quality_delta >= cfg.min_tradeoff_quality_gain - tol
            and ci.ci_lower >= -tol
            and quality_delta > tol
        )
    else:
        significant_quality_gain = (
            ci.ci_lower > tol
            or (quality_delta > cfg.epsilon + tol and ci.ci_lower >= -tol)
        )

    if (
        cand_cost < base_cost - tol
        and base_eff is not None
        and cand_eff is not None
        and cand_eff > base_eff + tol
    ):
        return CandidatePromotionDecision(
            promoted=True,
            classification=PromotionClassification.PROMOTED_EFFICIENCY,
            non_inferiority_passed=True,
            epsilon=cfg.epsilon,
            cost_metric_used=metric_used,
            paired_tasks=len(paired),
            baseline_quality=base_metrics.suite_quality,
            candidate_quality=cand_metrics.suite_quality,
            quality_delta=quality_delta,
            quality_bootstrap_ci=ci,
            baseline_cost=base_cost,
            candidate_cost=cand_cost,
            cost_delta=cost_delta,
            baseline_efficiency=base_eff,
            candidate_efficiency=cand_eff,
            efficiency_ratio=eff_ratio,
            baseline_metrics=base_metrics,
            candidate_metrics=cand_metrics,
            reasons=["lower_cost_within_non_inferiority_gate"],
        )

    if cand_cost <= base_cost + tol and quality_delta > tol and ci.ci_lower >= -tol:
        return CandidatePromotionDecision(
            promoted=True,
            classification=PromotionClassification.PROMOTED_EFFICIENCY,
            non_inferiority_passed=True,
            epsilon=cfg.epsilon,
            cost_metric_used=metric_used,
            paired_tasks=len(paired),
            baseline_quality=base_metrics.suite_quality,
            candidate_quality=cand_metrics.suite_quality,
            quality_delta=quality_delta,
            quality_bootstrap_ci=ci,
            baseline_cost=base_cost,
            candidate_cost=cand_cost,
            cost_delta=cost_delta,
            baseline_efficiency=base_eff,
            candidate_efficiency=cand_eff,
            efficiency_ratio=eff_ratio,
            baseline_metrics=base_metrics,
            candidate_metrics=cand_metrics,
            reasons=["higher_quality_at_non_higher_cost"],
        )

    if cand_cost > base_cost + tol and significant_quality_gain:
        return CandidatePromotionDecision(
            promoted=False,
            classification=PromotionClassification.COST_QUALITY_TRADEOFF,
            non_inferiority_passed=True,
            epsilon=cfg.epsilon,
            cost_metric_used=metric_used,
            paired_tasks=len(paired),
            baseline_quality=base_metrics.suite_quality,
            candidate_quality=cand_metrics.suite_quality,
            quality_delta=quality_delta,
            quality_bootstrap_ci=ci,
            baseline_cost=base_cost,
            candidate_cost=cand_cost,
            cost_delta=cost_delta,
            baseline_efficiency=base_eff,
            candidate_efficiency=cand_eff,
            efficiency_ratio=eff_ratio,
            baseline_metrics=base_metrics,
            candidate_metrics=cand_metrics,
            reasons=["higher_quality_with_higher_cost_requires_explicit_tradeoff_review"],
        )

    return CandidatePromotionDecision(
        promoted=False,
        classification=PromotionClassification.REJECTED_COST_INFLATION,
        non_inferiority_passed=True,
        epsilon=cfg.epsilon,
        cost_metric_used=metric_used,
        paired_tasks=len(paired),
        baseline_quality=base_metrics.suite_quality,
        candidate_quality=cand_metrics.suite_quality,
        quality_delta=quality_delta,
        quality_bootstrap_ci=ci,
        baseline_cost=base_cost,
        candidate_cost=cand_cost,
        cost_delta=cost_delta,
        baseline_efficiency=base_eff,
        candidate_efficiency=cand_eff,
        efficiency_ratio=eff_ratio,
        baseline_metrics=base_metrics,
        candidate_metrics=cand_metrics,
        reasons=["no_efficiency_gain_under_non_inferiority_gate"],
    )
