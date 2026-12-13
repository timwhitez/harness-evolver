"""Applicability conditions and provenance helpers for change evaluations.

Distinguishes three independent layers for historical change evaluations:
1. Comparable result conditions: actual Worker config, task/split identity,
   evaluator, and tool/environment interface.
2. Updater provenance: which outer updater runner/model/reasoning produced the patch.
3. Harness change identity: base -> candidate commit/diff/packet identity.

Changing updater provenance or candidate commit alone never makes an evaluation
non-comparable. Missing, partial, conflicting, or non-unique source records
resolve strictly to ``unknown`` without backfilling from the current run.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from bench.worker_metrics import compute_ratio_of_totals_efficiency
from hl.model_scope import (
    MODEL_SCOPE_KEYS,
    model_scope_from_config,
    normalize_model_config,
    validate_distinct_model_pair,
)
from hl.task_identity import DatasetTaskResolver, resolve_arms_scheduled_tasks
from hl.types import (
    CrossModelTransferEvaluation,
    CrossModelTransferTag,
    SuiteEfficiencyMetrics,
    trial_is_infrastructure_failure,
)

COMPARABILITY_DIMENSIONS = (
    "worker_config",
    "task_split",
    "evaluator",
    "tool_env_interface",
)


def parse_model_scope_string(model_scope: str) -> dict[str, str]:
    """Parse a canonical ``key=value|...`` model_scope string into a dict."""
    parsed: dict[str, str] = {}
    for segment in str(model_scope or "").split("|"):
        if "=" not in segment:
            continue
        key, value = segment.split("=", 1)
        key = key.strip()
        value = value.strip()
        if key in MODEL_SCOPE_KEYS and value:
            parsed[key] = value
    return parsed


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _extract_worker_mapping_parts(raw_config: Mapping[str, Any]) -> list[dict[str, str]]:
    """Extract normalized worker-config representations from a single mapping."""
    parts: list[dict[str, str]] = []
    nested_scope = raw_config.get("scope")
    if isinstance(nested_scope, str) and nested_scope.strip():
        parsed = normalize_model_config(parse_model_scope_string(nested_scope))
        if parsed:
            parts.append(parsed)
    nested_cfg = raw_config.get("config")
    if isinstance(nested_cfg, Mapping):
        norm_cfg = normalize_model_config(nested_cfg)
        if norm_cfg:
            parts.append(norm_cfg)
    flat_norm = normalize_model_config(raw_config)
    if flat_norm:
        parts.append(flat_norm)
    return parts


def _normalize_worker_config(
    raw_config: Mapping[str, Any] | None,
    *,
    fallback_model: str = "",
    raw_model_scope: str = "",
    extra_configs: list[Mapping[str, Any]] | None = None,
    extra_model_scopes: list[str] | None = None,
) -> tuple[dict[str, str] | None, str | None, dict[str, str], str | None]:
    """Return (canonical_dict, canonical_scope, partial_hints, conflict_reason).

    Multiple worker identity representations inside the same record are each
    normalized independently via ``normalize_model_config`` and compared on
    overlapping known fields. Any contradiction preserves a conflict reason
    and resolves to unknown instead of overwriting by field priority; consistent
    or genuinely complementary sources are merged.
    """
    parts: list[dict[str, str]] = []

    scopes: list[str] = []
    if raw_model_scope:
        scopes.append(raw_model_scope)
    if extra_model_scopes:
        scopes.extend(s for s in extra_model_scopes if s)
    for scope_str in scopes:
        parsed = normalize_model_config(parse_model_scope_string(scope_str))
        if parsed:
            parts.append(parsed)

    configs: list[Mapping[str, Any]] = []
    if isinstance(raw_config, Mapping):
        configs.append(raw_config)
    if extra_configs:
        configs.extend(c for c in extra_configs if isinstance(c, Mapping))
    for cfg in configs:
        parts.extend(_extract_worker_mapping_parts(cfg))

    merged: dict[str, str] = {}
    for part in parts:
        for key, value in part.items():
            if not value:
                continue
            if key in merged and merged[key] != value:
                return None, None, {}, "conflicting_worker_config"
            merged[key] = value

    normalized = normalize_model_config(merged, fallback_model=fallback_model)
    if not normalized:
        return None, None, {}, None
    # Require both provider and model for a minimum known Worker identity.
    if not normalized.get("provider") or not normalized.get("model"):
        return None, None, dict(normalized), None
    scope = model_scope_from_config(normalized)
    if not scope:
        return None, None, dict(normalized), None
    return normalized, scope, {}, None


def _normalize_task_split(mapping: Mapping[str, Any]) -> tuple[Any | None, bool]:
    explicit = mapping.get("task_split")
    if isinstance(explicit, Mapping):
        cleaned = {
            str(k): str(v).strip()
            for k, v in explicit.items()
            if v is not None and str(v).strip() != ""
        }
        has_identity = any(
            k in cleaned for k in ("split", "task_split", "holdout_mode", "dataset", "task_pool")
        )
        return (cleaned, False) if has_identity else (None, bool(cleaned))
    if isinstance(explicit, str) and explicit.strip():
        return {"split": explicit.strip()}, False

    parts: dict[str, str] = {}
    for key in ("split", "holdout_mode", "task_pool"):
        val = mapping.get(key)
        if val is not None and str(val).strip():
            parts[key] = str(val).strip()
    dataset = mapping.get("dataset") or mapping.get("dataset_path")
    if dataset is not None and str(dataset).strip():
        raw_dataset = str(dataset).strip().rstrip("/")
        parts["dataset"] = Path(raw_dataset).name if "/" in raw_dataset else raw_dataset
    task_meta = mapping.get("task_metadata")
    if isinstance(task_meta, Mapping):
        for key in ("split", "task_split", "holdout_mode", "dataset"):
            val = task_meta.get(key)
            if val is not None and str(val).strip() and key not in parts:
                parts[key] = str(val).strip()
    if parts:
        for extra_key in ("holdout_fraction", "holdout_seed"):
            val = mapping.get(extra_key)
            if val is not None and str(val).strip() != "":
                parts[extra_key] = str(val).strip()
        return parts, False

    partial = any(
        mapping.get(k) is not None and str(mapping.get(k)).strip() != ""
        for k in ("holdout_fraction", "holdout_seed")
    )
    return None, partial


def _normalize_evaluator(mapping: Mapping[str, Any]) -> tuple[Any | None, bool]:
    explicit = mapping.get("evaluator")
    if isinstance(explicit, Mapping):
        cleaned = {
            str(k): str(v).strip()
            for k, v in explicit.items()
            if v is not None and str(v).strip() != ""
        }
        return (cleaned, False) if cleaned else (None, False)
    if isinstance(explicit, str) and explicit.strip():
        return {"evaluator": explicit.strip()}, False

    parts: dict[str, str] = {}
    for key in ("verifier", "harbor_version", "evaluator_interface", "agent"):
        val = mapping.get(key)
        if val is not None and str(val).strip():
            parts[key] = str(val).strip()
    if parts:
        return parts, False
    return None, False


def _normalize_tool_env_interface(mapping: Mapping[str, Any]) -> tuple[Any | None, bool]:
    explicit = mapping.get("tool_env_interface") or mapping.get("tool_interface") or mapping.get("environment_interface")
    if isinstance(explicit, Mapping):
        cleaned = {
            str(k): (v if isinstance(v, bool) else str(v).strip())
            for k, v in explicit.items()
            if v is not None and str(v).strip() != ""
        }
        return (cleaned, False) if cleaned else (None, False)
    if isinstance(explicit, str) and explicit.strip():
        return {"interface": explicit.strip()}, False

    parts: dict[str, Any] = {}
    for key in (
        "tool_result_archive_enabled",
        "network_hardened_environment",
        "sandbox",
        "environment_type",
        "harness_interface",
    ):
        if key in mapping and mapping.get(key) is not None:
            val = mapping.get(key)
            if isinstance(val, bool) or str(val).strip():
                parts[key] = val if isinstance(val, bool) else str(val).strip()
    if parts:
        return parts, False
    return None, False


def extract_condition_observation(source: Mapping[str, Any] | None) -> dict[str, Any]:
    """Extract a single-artifact condition observation (never backfilling)."""
    if not isinstance(source, Mapping):
        return {"values": {}, "partial": {}, "partial_worker": {}, "conflicts": {}}

    values: dict[str, Any] = {}
    partial: dict[str, str] = {}
    partial_worker: dict[str, str] = {}
    conflicts: dict[str, str] = {}

    nested_dicts: list[Mapping[str, Any]] = []
    for nested_key in ("comparability_conditions", "evaluation_conditions"):
        candidate = source.get(nested_key)
        if isinstance(candidate, Mapping):
            nested_dicts.append(candidate)

    merged_source: dict[str, Any] = dict(source)
    for nested in nested_dicts:
        for k, v in nested.items():
            if k not in merged_source or merged_source[k] in (None, "", {}):
                merged_source[k] = v

    worker_configs: list[Mapping[str, Any]] = []
    worker_scopes: list[str] = []
    for container in (source, *nested_dicts):
        raw_s = str(container.get("model_scope") or "").strip()
        if raw_s:
            worker_scopes.append(raw_s)
        for worker_key in ("worker_config", "model_config", "agent_config"):
            raw_w = container.get(worker_key)
            if isinstance(raw_w, Mapping) and raw_w:
                worker_configs.append(raw_w)

    fallback_model = str(merged_source.get("model_used") or merged_source.get("model") or "")
    has_model_conflict = bool(merged_source.get("model_identity_conflict")) or (
        fallback_model.strip().lower() == "multiple"
    )
    if has_model_conflict:
        conflicts["worker_config"] = "conflicting_worker_config"
        partial["worker_config"] = "conflicting_worker_config"
    else:
        worker_dict, worker_scope, worker_partial, worker_conflict = _normalize_worker_config(
            worker_configs[0] if worker_configs else None,
            fallback_model=fallback_model,
            raw_model_scope=worker_scopes[0] if worker_scopes else "",
            extra_configs=worker_configs[1:],
            extra_model_scopes=worker_scopes[1:],
        )
        # Also detect an explicit contradiction between trial.model_used and
        # metadata.model_config (complete OR partial) when both are recorded.
        worker_ref = worker_dict if worker_dict is not None else worker_partial
        if (
            not worker_conflict
            and fallback_model
            and isinstance(worker_ref, Mapping)
            and (worker_ref.get("model") or worker_ref.get("provider"))
        ):
            from bench._harbor_issue9_base import HarborRunner

            cfg_p = str(worker_ref.get("provider") or "")
            cfg_m = str(worker_ref.get("model") or "")
            eff_cfg_p, norm_cfg_m = HarborRunner._canonical_model_pair(cfg_p, cfg_m)
            eff_obs_p, norm_obs_m = HarborRunner._canonical_model_pair("", fallback_model)
            openrouter_split = (
                eff_cfg_p == "openrouter"
                and eff_obs_p
                and eff_obs_p != "openrouter"
                and norm_cfg_m == f"{eff_obs_p}/{norm_obs_m}"
            )
            if not openrouter_split:
                if norm_cfg_m and norm_obs_m and norm_cfg_m != norm_obs_m:
                    worker_conflict = "conflicting_worker_config"
                elif (
                    eff_cfg_p
                    and eff_obs_p
                    and not HarborRunner._providers_compatible(eff_cfg_p, eff_obs_p)
                ):
                    worker_conflict = "conflicting_worker_config"
        if worker_conflict:
            conflicts["worker_config"] = worker_conflict
            partial["worker_config"] = worker_conflict
        elif worker_scope and worker_dict is not None:
            values["worker_config"] = {"scope": worker_scope, "config": worker_dict}
        elif worker_partial:
            partial["worker_config"] = "partial_worker_config"
            partial_worker = worker_partial

    task_split, split_partial = _normalize_task_split(merged_source)
    if task_split is not None:
        values["task_split"] = task_split
    elif split_partial:
        partial["task_split"] = "partial_task_split"

    evaluator, eval_partial = _normalize_evaluator(merged_source)
    if evaluator is not None:
        values["evaluator"] = evaluator
    elif eval_partial:
        partial["evaluator"] = "partial_evaluator"

    tool_env, tool_partial = _normalize_tool_env_interface(merged_source)
    if tool_env is not None:
        values["tool_env_interface"] = tool_env
    elif tool_partial:
        partial["tool_env_interface"] = "partial_tool_env_interface"

    return {
        "values": values,
        "partial": partial,
        "partial_worker": partial_worker,
        "conflicts": conflicts,
    }


def _model_strings_conflict(first: str, second: str) -> bool:
    a = str(first or "").strip()
    b = str(second or "").strip()
    if not a or not b:
        return False
    if a.lower() == "multiple" or b.lower() == "multiple":
        return True
    from bench._harbor_issue9_base import HarborRunner

    pa, ma = HarborRunner._canonical_model_pair("", a)
    pb, mb = HarborRunner._canonical_model_pair("", b)
    if ma and mb and ma != mb:
        return True
    if pa and pb and not HarborRunner._providers_compatible(pa, pb):
        return True
    return False


def _merge_compatible_model_strings(first: str, second: str) -> str:
    a = str(first or "").strip()
    b = str(second or "").strip()
    if not a:
        return b
    if not b:
        return a
    from bench._harbor_issue9_base import HarborRunner

    pa, _ = HarborRunner._canonical_model_pair("", a)
    pb, _ = HarborRunner._canonical_model_pair("", b)
    if not pa and pb:
        return b
    return a


def extract_trial_observation(trial: Any) -> dict[str, Any]:
    """Extract condition observation from a TrialResult or trial summary dict."""
    if isinstance(trial, Mapping):
        metadata = trial.get("metadata") if isinstance(trial.get("metadata"), Mapping) else {}
        combined = {**dict(metadata), **dict(trial)}
        top_model = str(trial.get("model_used") or "").strip()
        meta_model = str(metadata.get("model_used") or "").strip()
        if top_model and meta_model and _model_strings_conflict(top_model, meta_model):
            combined["model_identity_conflict"] = True
        elif top_model or meta_model:
            combined["model_used"] = _merge_compatible_model_strings(top_model, meta_model)
        return extract_condition_observation(combined)
    metadata = getattr(trial, "metadata", {}) or {}
    combined: dict[str, Any] = dict(metadata) if isinstance(metadata, Mapping) else {}
    top_model = str(getattr(trial, "model_used", "") or "").strip()
    meta_model = str(combined.get("model_used") or "").strip()
    if top_model and meta_model and _model_strings_conflict(top_model, meta_model):
        combined["model_identity_conflict"] = True
    elif top_model or meta_model:
        combined["model_used"] = _merge_compatible_model_strings(top_model, meta_model)
    return extract_condition_observation(combined)


def merge_condition_observations(
    observations: list[dict[str, Any]],
    *,
    ambiguous_reasons: list[str] | None = None,
) -> dict[str, Any]:
    """Merge condition observations, marking missing/partial/conflicting as unknown."""
    merged_values: dict[str, Any] = {}
    status_by_dim: dict[str, str] = {}
    reasons: list[str] = list(ambiguous_reasons or [])

    if ambiguous_reasons:
        for dim in COMPARABILITY_DIMENSIONS:
            status_by_dim[dim] = "unknown"
        return {
            "complete": False,
            "conditions": {},
            "status_by_dimension": status_by_dim,
            "reasons": sorted(set(reasons)),
        }

    for dim in COMPARABILITY_DIMENSIONS:
        distinct_by_key: dict[str, Any] = {}
        partial_reason = ""
        conflict_reasons: list[str] = []
        partial_worker_hints: list[dict[str, str]] = []
        for obs in observations:
            c_reason = (obs.get("conflicts") or {}).get(dim)
            if c_reason:
                conflict_reasons.append(str(c_reason))
            val = (obs.get("values") or {}).get(dim)
            if val is not None:
                key = val["scope"] if dim == "worker_config" else _canonical_json(val)
                distinct_by_key[key] = val
            p_reason = (obs.get("partial") or {}).get(dim)
            if p_reason == f"conflicting_{dim}":
                conflict_reasons.append(str(p_reason))
            elif p_reason and not partial_reason:
                partial_reason = p_reason
            if dim == "worker_config" and obs.get("partial_worker"):
                partial_worker_hints.append(dict(obs["partial_worker"]))

        if conflict_reasons:
            status_by_dim[dim] = "unknown"
            reasons.extend(conflict_reasons)
        elif len(distinct_by_key) > 1:
            status_by_dim[dim] = "unknown"
            reasons.append(f"conflicting_{dim}")
        elif len(distinct_by_key) == 1:
            only_val = next(iter(distinct_by_key.values()))
            if dim == "worker_config" and partial_worker_hints:
                # A partial hint from another source conflicts if any key disagrees.
                only_cfg = only_val.get("config") or {}
                conflict = any(
                    hint_val != only_cfg.get(hint_key)
                    for hint in partial_worker_hints
                    for hint_key, hint_val in hint.items()
                    if hint_key in only_cfg and hint_val
                )
                if conflict:
                    status_by_dim[dim] = "unknown"
                    reasons.append("conflicting_worker_config")
                    continue
            merged_values[dim] = only_val
            status_by_dim[dim] = "known"
        else:
            status_by_dim[dim] = "unknown"
            reasons.append(partial_reason or f"missing_{dim}")

    complete = all(status_by_dim[dim] == "known" for dim in COMPARABILITY_DIMENSIONS)
    return {
        "complete": complete,
        "conditions": merged_values,
        "status_by_dimension": status_by_dim,
        "reasons": sorted(set(reasons)),
    }


def _dimension_canonical_key(dim: str, value: Any) -> str:
    if dim == "worker_config" and isinstance(value, Mapping):
        return str(value.get("scope") or "")
    return _canonical_json(value)


def compare_evaluation_applicability(
    historical: Mapping[str, Any],
    current: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare historical vs current comparability conditions.

    Empty equality never proves compatibility: if either side is missing,
    partial, conflicting, or ambiguous on any dimension without a known
    mismatch on another dimension, applicability is ``unknown``.
    """
    hist_conds = historical.get("conditions") or {}
    curr_conds = current.get("conditions") or {}
    hist_reasons = list(historical.get("reasons") or [])
    curr_reasons = list(current.get("reasons") or [])

    mismatched: list[str] = []
    missing_or_conflicting: list[str] = []

    for dim in COMPARABILITY_DIMENSIONS:
        h_val = hist_conds.get(dim)
        c_val = curr_conds.get(dim)
        if h_val is not None and c_val is not None:
            if _dimension_canonical_key(dim, h_val) != _dimension_canonical_key(dim, c_val):
                mismatched.append(dim)
        else:
            missing_or_conflicting.append(dim)

    if mismatched:
        status = "cross_environment"
        comparable = False
        reasons = [f"mismatched_{dim}" for dim in mismatched]
    elif missing_or_conflicting or hist_reasons or curr_reasons:
        status = "unknown"
        comparable = False
        reasons = sorted(
            set(
                hist_reasons
                + [f"current_{r}" for r in curr_reasons]
                + [f"incomplete_{dim}" for dim in missing_or_conflicting]
            )
        )
    else:
        status = "applicable"
        comparable = True
        reasons = ["all_minimum_conditions_matched"]

    return {
        "status": status,
        "comparable": comparable,
        "mismatched_dimensions": mismatched,
        "missing_or_conflicting_dimensions": missing_or_conflicting,
        "reasons": reasons,
        "historical_conditions": dict(hist_conds),
        "current_conditions": dict(curr_conds),
    }


def extract_updater_provenance(source: Mapping[str, Any] | None) -> dict[str, str]:
    """Extract outer updater provenance separately from result comparability."""
    if not isinstance(source, Mapping):
        return {}
    nested = source.get("updater_provenance")
    merged = dict(source)
    if isinstance(nested, Mapping):
        merged.update(nested)
    provenance: dict[str, str] = {}
    for out_key, in_keys in (
        ("updater_runner", ("updater_runner", "runner")),
        ("updater_model", ("updater_model", "model")),
        ("updater_reasoning_effort", ("updater_reasoning_effort", "reasoning_effort")),
    ):
        for key in in_keys:
            val = merged.get(key)
            if val is not None and str(val).strip():
                provenance[out_key] = str(val).strip()
                break
    return provenance


def extract_harness_change_identity(source: Mapping[str, Any] | None) -> dict[str, Any]:
    """Extract base -> candidate harness change identity separately from comparability."""
    if not isinstance(source, Mapping):
        return {}
    nested = source.get("harness_change_identity")
    merged = dict(source)
    if isinstance(nested, Mapping):
        merged.update(nested)
    identity: dict[str, Any] = {}
    for key in ("packet_id", "base_commit", "candidate_commit", "diff_sha256", "base_harness_version"):
        val = merged.get(key)
        if val is not None and str(val).strip():
            identity[key] = str(val).strip()
    changed_files = merged.get("changed_files")
    if isinstance(changed_files, list) and changed_files:
        identity["changed_files"] = [str(item) for item in changed_files[:20]]
    return identity

def compute_harness_gain_ratio(
    baseline_metric: float | None,
    candidate_metric: float | None,
) -> float | None:
    """Compute multiplicative harness gain ratio G_k(h_1 | h_0; m) = M(h_1; m) / M(h_0; m)."""
    if baseline_metric is None or candidate_metric is None:
        return None
    if isinstance(baseline_metric, bool) or isinstance(candidate_metric, bool):
        return None
    try:
        base_val = float(baseline_metric)
        cand_val = float(candidate_metric)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(base_val) and math.isfinite(cand_val)):
        return None
    if base_val <= 0.0 or cand_val < 0.0:
        return None
    return cand_val / base_val


def _scheduled_trials_only(
    trials: Sequence[Any],
    *,
    exclude_finalized_infrastructure: bool = True,
) -> list[Any]:
    return [
        t for t in trials
        if not (exclude_finalized_infrastructure and trial_is_infrastructure_failure(t))
    ]


def _unpack_transfer_arm(
    arm: Any,
    *,
    token_weights: Any = None,
    rate_card: Any = None,
    strict_verified_flag: bool = True,
    exclude_finalized_infrastructure: bool = True,
) -> tuple[dict[str, Any], SuiteEfficiencyMetrics | None, dict[str, float], list[Any] | None]:
    """Normalize an arm input into (conditions, suite_metrics, scalar_metrics, scheduled_trials)."""
    scalar_metrics: dict[str, float] = {}
    scheduled_trials: list[Any] | None = None
    if isinstance(arm, Mapping):
        trials = arm.get("trials")
        if isinstance(trials, Sequence) and not isinstance(trials, (str, bytes)):
            trial_list = list(trials)
            scheduled_trials = _scheduled_trials_only(
                trial_list,
                exclude_finalized_infrastructure=exclude_finalized_infrastructure,
            )
            obs = [extract_trial_observation(t) for t in trial_list]
            if any(
                k in arm
                for k in (
                    "comparability_conditions",
                    "evaluation_conditions",
                    "worker_config",
                    "model_scope",
                    "task_split",
                    "evaluator",
                    "tool_env_interface",
                )
            ):
                obs.append(extract_condition_observation(arm))
            merged_conds = merge_condition_observations(obs)
            suite_metrics = compute_ratio_of_totals_efficiency(
                trial_list,
                token_weights=token_weights,
                rate_card=rate_card,
                strict_verified_flag=strict_verified_flag,
                exclude_finalized_infrastructure=exclude_finalized_infrastructure,
            )
        else:
            raw_tids = arm.get("scheduled_task_ids")
            if raw_tids is None:
                raw_tids = arm.get("task_ids")
            if isinstance(raw_tids, Sequence) and not isinstance(raw_tids, (str, bytes)):
                scheduled_trials = [{"task_id": tid} for tid in raw_tids]
            if "conditions" in arm and "status_by_dimension" in arm:
                merged_conds = dict(arm)
            else:
                merged_conds = merge_condition_observations([extract_condition_observation(arm)])
            raw_metrics = arm.get("metrics")
            if isinstance(raw_metrics, SuiteEfficiencyMetrics):
                suite_metrics = raw_metrics
            elif isinstance(raw_metrics, Mapping) and "scheduled_runs" in raw_metrics:
                suite_metrics = SuiteEfficiencyMetrics.model_validate(raw_metrics)
            else:
                suite_metrics = None
                metric_src = raw_metrics if isinstance(raw_metrics, Mapping) else arm
                metric_keys = (
                    "eta_cost", "eta_tau", "eta_tokens", "quality", "suite_quality", "metric",
                )
                for m_key in metric_keys:
                    val = metric_src.get(m_key)
                    if val is not None and not isinstance(val, bool):
                        try:
                            f_val = float(val)
                        except (TypeError, ValueError):
                            continue
                        if math.isfinite(f_val):
                            canon_key = "quality" if m_key == "suite_quality" else m_key
                            scalar_metrics[canon_key] = f_val
    elif isinstance(arm, Sequence) and not isinstance(arm, (str, bytes)):
        trial_list = list(arm)
        scheduled_trials = _scheduled_trials_only(
            trial_list,
            exclude_finalized_infrastructure=exclude_finalized_infrastructure,
        )
        merged_conds = merge_condition_observations(
            [extract_trial_observation(t) for t in trial_list]
        )
        suite_metrics = compute_ratio_of_totals_efficiency(
            trial_list,
            token_weights=token_weights,
            rate_card=rate_card,
            strict_verified_flag=strict_verified_flag,
            exclude_finalized_infrastructure=exclude_finalized_infrastructure,
        )
    else:
        merged_conds = merge_condition_observations([])
        suite_metrics = None

    if suite_metrics is not None:
        if suite_metrics.eta_cost is not None:
            scalar_metrics.setdefault("eta_cost", suite_metrics.eta_cost)
        if suite_metrics.eta_tau is not None:
            scalar_metrics.setdefault("eta_tau", suite_metrics.eta_tau)
        if (
            suite_metrics.exact_exclusive_tokens is not None
            and suite_metrics.exact_exclusive_tokens.get("total_tokens", 0) > 0
        ):
            scalar_metrics.setdefault(
                "eta_tokens",
                suite_metrics.verified_value_total
                / float(suite_metrics.exact_exclusive_tokens["total_tokens"]),
            )
        if suite_metrics.scheduled_runs > 0:
            scalar_metrics.setdefault("quality", suite_metrics.suite_quality)
    return merged_conds, suite_metrics, scalar_metrics, scheduled_trials


def _check_cross_model_scheduled_task_sets(
    *,
    flash_baseline_trials: Sequence[Any] | None,
    flash_candidate_trials: Sequence[Any] | None,
    strong_baseline_trials: Sequence[Any] | None,
    strong_candidate_trials: Sequence[Any] | None,
    dataset_path: str | Path | None = None,
    task_resolver: DatasetTaskResolver | None = None,
    exclude_finalized_infrastructure: bool = True,
) -> list[str]:
    named = (
        ("flash_baseline", flash_baseline_trials),
        ("flash_candidate", flash_candidate_trials),
        ("strong_baseline", strong_baseline_trials),
        ("strong_candidate", strong_candidate_trials),
    )
    provided_flags = [trials is not None for _, trials in named]
    if not any(provided_flags):
        return []
    if not all(provided_flags):
        return ["mixed_trial_and_scalar_arms_missing_scheduled_task_set"]

    sched_arms = [
        _scheduled_trials_only(
            list(trials or ()),
            exclude_finalized_infrastructure=exclude_finalized_infrastructure,
        )
        for _, trials in named
    ]
    arm_maps, arm_errors = resolve_arms_scheduled_tasks(
        sched_arms,
        dataset_path=dataset_path,
        task_resolver=task_resolver,
    )
    reasons: list[str] = []
    for (arm_name, _), sched, errs in zip(named, sched_arms, arm_errors, strict=True):
        if not sched:
            reasons.append(f"{arm_name}:empty_scheduled_tasks")
        for err in errs:
            reasons.append(f"{arm_name}:{err}")
    if reasons:
        return reasons

    fb_set = set(arm_maps[0])
    fc_set = set(arm_maps[1])
    sb_set = set(arm_maps[2])
    sc_set = set(arm_maps[3])
    if fb_set != fc_set:
        reasons.append("flash_within:mismatched_scheduled_task_set")
    if sb_set != sc_set:
        reasons.append("strong_within:mismatched_scheduled_task_set")
    if fb_set != sb_set or fc_set != sc_set:
        reasons.append("cross_tier:mismatched_scheduled_task_set")
    return reasons


def verify_cross_model_pair_applicability(
    *,
    flash_baseline_conditions: Mapping[str, Any],
    flash_candidate_conditions: Mapping[str, Any],
    strong_baseline_conditions: Mapping[str, Any],
    strong_candidate_conditions: Mapping[str, Any],
    flash_manifest: Mapping[str, Any] | None = None,
    strong_manifest: Mapping[str, Any] | None = None,
    flash_baseline_trials: Sequence[Any] | None = None,
    flash_candidate_trials: Sequence[Any] | None = None,
    strong_baseline_trials: Sequence[Any] | None = None,
    strong_candidate_trials: Sequence[Any] | None = None,
    dataset_path: str | Path | None = None,
    task_resolver: DatasetTaskResolver | None = None,
    exclude_finalized_infrastructure: bool = True,
) -> dict[str, Any]:
    """Verify #168 comparability and canonical scheduled task-set parity across 2x2 arms.

    1. Within m_flash, h_0 and h_1 must be ``applicable`` (identical worker_config,
       task_split, evaluator, and tool_env_interface) and share identical canonical
       scheduled task sets when trial sequences are supplied.
    2. Within m_strong, h_0 and h_1 must be ``applicable`` and share identical
       canonical scheduled task sets.
    3. Across m_flash vs m_strong, task_split, evaluator, tool_env_interface, and
       canonical scheduled task sets must match while worker_config represents two
       distinct, non-inverted model identifiers.
    4. Optional harness_change_identity fields on manifests must not conflict.
    """
    reasons: list[str] = []
    flash_within = compare_evaluation_applicability(
        flash_baseline_conditions,
        flash_candidate_conditions,
    )
    if flash_within["status"] != "applicable":
        reasons.extend(f"flash_within:{r}" for r in flash_within["reasons"])

    strong_within = compare_evaluation_applicability(
        strong_baseline_conditions,
        strong_candidate_conditions,
    )
    if strong_within["status"] != "applicable":
        reasons.extend(f"strong_within:{r}" for r in strong_within["reasons"])

    cross_tier = compare_evaluation_applicability(
        flash_baseline_conditions,
        strong_baseline_conditions,
    )
    for dim in cross_tier["missing_or_conflicting_dimensions"]:
        reasons.append(f"cross_tier:incomplete_{dim}")
    for dim in cross_tier["mismatched_dimensions"]:
        if dim != "worker_config":
            reasons.append(f"cross_tier:mismatched_{dim}")

    fb_worker = (flash_baseline_conditions.get("conditions") or {}).get("worker_config") or {}
    sb_worker = (strong_baseline_conditions.get("conditions") or {}).get("worker_config") or {}
    flash_scope = str(fb_worker.get("scope") or "")
    strong_scope = str(sb_worker.get("scope") or "")
    pair_check = validate_distinct_model_pair(flash_scope, strong_scope)
    if not pair_check["valid"]:
        reasons.append(f"cross_tier:{pair_check['reason']}")

    if flash_manifest is not None and strong_manifest is not None:
        flash_id = extract_harness_change_identity(flash_manifest)
        strong_id = extract_harness_change_identity(strong_manifest)
        for id_key in ("candidate_commit", "diff_sha256", "base_commit"):
            f_val = flash_id.get(id_key)
            s_val = strong_id.get(id_key)
            if f_val and s_val and f_val != s_val:
                reasons.append(f"mismatched_harness_change_{id_key}")

    reasons.extend(
        _check_cross_model_scheduled_task_sets(
            flash_baseline_trials=flash_baseline_trials,
            flash_candidate_trials=flash_candidate_trials,
            strong_baseline_trials=strong_baseline_trials,
            strong_candidate_trials=strong_candidate_trials,
            dataset_path=dataset_path,
            task_resolver=task_resolver,
            exclude_finalized_infrastructure=exclude_finalized_infrastructure,
        )
    )

    dedup_reasons = sorted(set(reasons))
    return {
        "valid": not dedup_reasons,
        "flash_scope": pair_check["flash_scope"],
        "strong_scope": pair_check["strong_scope"],
        "pair": pair_check,
        "reasons": dedup_reasons or ["cross_model_conditions_verified"],
    }


def evaluate_cross_model_transfer(
    *,
    flash_baseline: Any,
    flash_candidate: Any,
    strong_baseline: Any,
    strong_candidate: Any,
    metric: str = "auto",
    token_weights: Any = None,
    rate_card: Any = None,
    enforce_applicability: bool = True,
    strict_verified_flag: bool = True,
    exclude_finalized_infrastructure: bool = True,
    dataset_path: str | Path | None = None,
    task_resolver: DatasetTaskResolver | None = None,
    flash_manifest: Mapping[str, Any] | None = None,
    strong_manifest: Mapping[str, Any] | None = None,
) -> CrossModelTransferEvaluation:
    """Evaluate cross-model generational survival I_k = G_k(m_strong) / G_k(m_flash).

    Candidates whose positive Flash gain (G_k(m_flash) > 1.0) disappears on the
    stronger model (G_k(m_strong) <= 1.0) are automatically tagged
    ``model_specific_shim`` with ``retire_on_model_upgrade=True``.
    """
    fb_conds, _, fb_scalars, fb_trials = _unpack_transfer_arm(
        flash_baseline,
        token_weights=token_weights,
        rate_card=rate_card,
        strict_verified_flag=strict_verified_flag,
        exclude_finalized_infrastructure=exclude_finalized_infrastructure,
    )
    fc_conds, _, fc_scalars, fc_trials = _unpack_transfer_arm(
        flash_candidate,
        token_weights=token_weights,
        rate_card=rate_card,
        strict_verified_flag=strict_verified_flag,
        exclude_finalized_infrastructure=exclude_finalized_infrastructure,
    )
    sb_conds, _, sb_scalars, sb_trials = _unpack_transfer_arm(
        strong_baseline,
        token_weights=token_weights,
        rate_card=rate_card,
        strict_verified_flag=strict_verified_flag,
        exclude_finalized_infrastructure=exclude_finalized_infrastructure,
    )
    sc_conds, _, sc_scalars, sc_trials = _unpack_transfer_arm(
        strong_candidate,
        token_weights=token_weights,
        rate_card=rate_card,
        strict_verified_flag=strict_verified_flag,
        exclude_finalized_infrastructure=exclude_finalized_infrastructure,
    )

    task_set_reasons = _check_cross_model_scheduled_task_sets(
        flash_baseline_trials=fb_trials,
        flash_candidate_trials=fc_trials,
        strong_baseline_trials=sb_trials,
        strong_candidate_trials=sc_trials,
        dataset_path=dataset_path,
        task_resolver=task_resolver,
        exclude_finalized_infrastructure=False,
    )
    applicability = verify_cross_model_pair_applicability(
        flash_baseline_conditions=fb_conds,
        flash_candidate_conditions=fc_conds,
        strong_baseline_conditions=sb_conds,
        strong_candidate_conditions=sc_conds,
        flash_manifest=flash_manifest,
        strong_manifest=strong_manifest,
        flash_baseline_trials=fb_trials,
        flash_candidate_trials=fc_trials,
        strong_baseline_trials=sb_trials,
        strong_candidate_trials=sc_trials,
        dataset_path=dataset_path,
        task_resolver=task_resolver,
        exclude_finalized_infrastructure=False,
    )
    flash_scope = applicability["flash_scope"]
    strong_scope = applicability["strong_scope"]
    if task_set_reasons or (enforce_applicability and not applicability["valid"]):
        return CrossModelTransferEvaluation(
            tag=CrossModelTransferTag.INSUFFICIENT_COMPARABILITY,
            retire_on_model_upgrade=False,
            comparability_valid=False,
            flash_model_scope=flash_scope,
            strong_model_scope=strong_scope,
            comparability_reasons=(
                applicability["reasons"]
                if enforce_applicability
                else sorted(set(task_set_reasons))
            ),
        )

    candidate_order = (
        ("eta_cost", "eta_tau", "eta_tokens", "quality", "metric")
        if metric == "auto"
        else (metric,)
    )
    selected_metric: str | None = None
    for m_name in candidate_order:
        if all(m_name in arm_map for arm_map in (fb_scalars, fc_scalars, sb_scalars, sc_scalars)):
            selected_metric = m_name
            break

    if selected_metric is None:
        return CrossModelTransferEvaluation(
            tag=CrossModelTransferTag.INSUFFICIENT_COMPARABILITY,
            retire_on_model_upgrade=False,
            comparability_valid=False,
            flash_model_scope=flash_scope,
            strong_model_scope=strong_scope,
            comparability_reasons=[*applicability["reasons"], f"missing_metric:{metric}"],
        )

    fb_val = fb_scalars[selected_metric]
    fc_val = fc_scalars[selected_metric]
    sb_val = sb_scalars[selected_metric]
    sc_val = sc_scalars[selected_metric]
    g_flash = compute_harness_gain_ratio(fb_val, fc_val)
    g_strong = compute_harness_gain_ratio(sb_val, sc_val)
    if g_flash is None or g_strong is None or g_flash <= 0.0:
        return CrossModelTransferEvaluation(
            tag=CrossModelTransferTag.INSUFFICIENT_COMPARABILITY,
            retire_on_model_upgrade=False,
            comparability_valid=False,
            metric_used=selected_metric,
            flash_model_scope=flash_scope,
            strong_model_scope=strong_scope,
            flash_baseline_metric=fb_val,
            flash_candidate_metric=fc_val,
            strong_baseline_metric=sb_val,
            strong_candidate_metric=sc_val,
            gain_flash=g_flash,
            gain_strong=g_strong,
            comparability_reasons=["nonpositive_baseline_or_undefined_gain_ratio"],
        )

    ik = g_strong / g_flash
    excess_retention = (
        (g_strong - 1.0) / (g_flash - 1.0)
        if g_flash > 1.0
        else None
    )

    if g_flash > 1.0 and g_strong <= 1.0:
        tag = CrossModelTransferTag.MODEL_SPECIFIC_SHIM
        retire = True
    elif g_flash > 1.0 and g_strong > 1.0:
        tag = CrossModelTransferTag.PERSISTENT_GAIN
        retire = False
    elif g_flash <= 1.0 and g_strong > 1.0:
        tag = CrossModelTransferTag.STRONG_MODEL_ONLY_GAIN
        retire = False
    else:
        tag = CrossModelTransferTag.NO_CROSS_MODEL_GAIN
        retire = True

    return CrossModelTransferEvaluation(
        tag=tag,
        retire_on_model_upgrade=retire,
        comparability_valid=applicability["valid"],
        metric_used=selected_metric,
        flash_model_scope=flash_scope,
        strong_model_scope=strong_scope,
        flash_baseline_metric=fb_val,
        flash_candidate_metric=fc_val,
        strong_baseline_metric=sb_val,
        strong_candidate_metric=sc_val,
        gain_flash=g_flash,
        gain_strong=g_strong,
        interaction_ratio_ik=ik,
        excess_gain_retention=excess_retention,
        comparability_reasons=applicability["reasons"],
    )
