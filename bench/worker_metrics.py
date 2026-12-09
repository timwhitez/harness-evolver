"""Worker counters and suite-level Ratio-of-Totals efficiency accounting.

Worker turn/tool counters remain direct observations separate from provider
usage/API calls. Suite-level efficiency computes W / sum(c_k) across all
scheduled non-infrastructure runs so failed, timed-out, unverified, and
0-score runs contribute 0 to W and 100% of their consumed resources to the
denominator. Missing cache-read breakdowns or unconfigured rate schedules
remain None rather than fabricated zeros or estimated prices.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

from bench.usage import USAGE_SCHEMA
from hl.types import (
    PriceRateCard,
    SuiteEfficiencyMetrics,
    TokenWeightSchedule,
    trial_is_infrastructure_failure,
)


def valid_turn_count(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


def worker_metrics_metadata(turn_count: int | None, status: str,
                            schema: str = "worker_metrics_v1") -> dict[str, Any]:
    return {
        "turn_count": turn_count,
        "worker_metrics_observation": {
            "schema": schema,
            "status": status,
            "turn_count_semantics": "rust_model_request_attempts",
            "tool_calls_semantics": "logical_outcomes_including_bootstrap"
                if schema == "worker_metrics_v1" else "legacy_unspecified",
        },
    }


def harbor_worker_metrics(trial: dict[str, Any]) -> dict[str, Any]:
    metadata = (trial.get("agent_result") or {}).get("metadata") or {}
    count = valid_turn_count(metadata.get("turn_count"))
    observation = metadata.get("worker_metrics_observation")
    native = isinstance(observation, dict) and observation.get("schema") == "worker_metrics_v1"
    status = observation.get("status") if isinstance(observation, dict) and native else "legacy"
    if count is None or status not in {"complete", "partial", "legacy"}:
        status = "unknown"
    return worker_metrics_metadata(count, status, "worker_metrics_v1" if native else "legacy")


def aggregate_worker_metrics(attempts: list[Any]) -> dict[str, Any]:
    counts = [attempt.turn_count for attempt in attempts]
    count = sum(counts) if counts and all(value is not None for value in counts) else None
    statuses = [attempt.metadata.get("worker_metrics_observation", {}).get("status")
                for attempt in attempts]
    native = all(attempt.metadata.get("worker_metrics_observation", {}).get("schema")
                 == "worker_metrics_v1" for attempt in attempts)
    status = "complete" if count is not None and native and all(s == "complete" for s in statuses) \
        else "partial" if count is not None else "unknown"
    return worker_metrics_metadata(count, status, "worker_metrics_v1" if native else "legacy")


def _get_field(trial: Any, key: str, default: Any = None) -> Any:
    if isinstance(trial, Mapping):
        return trial.get(key, default)
    return getattr(trial, key, default)


def _valid_nonnegative_int(value: Any) -> int | None:
    if type(value) is int and 0 <= value <= 2**63 - 1:
        return value
    return None


def coerce_token_weight_schedule(
    schedule: TokenWeightSchedule | Mapping[str, Any] | tuple[float, float, float] | None,
) -> TokenWeightSchedule | None:
    if schedule is None:
        return None
    if isinstance(schedule, TokenWeightSchedule):
        return schedule
    return TokenWeightSchedule.model_validate(schedule)


def coerce_price_rate_card(
    rate_card: PriceRateCard | Mapping[str, Any] | tuple[float, float, float] | None,
) -> PriceRateCard | None:
    if rate_card is None:
        return None
    if isinstance(rate_card, PriceRateCard):
        return rate_card
    return PriceRateCard.model_validate(rate_card)


def trial_verified_value(
    trial: Any,
    *,
    strict_verified_flag: bool = True,
) -> float:
    """Return verified passing value contributed to numerator W.

    Uses an explicit ``status == "passed"`` allowlist and requires
    ``verified is True`` by default so unverified or non-passed runs always
    contribute 0.0 to W.
    """
    raw_status = _get_field(trial, "status", "")
    status = str(getattr(raw_status, "value", raw_status) or "").strip().lower()
    if status != "passed":
        return 0.0
    if strict_verified_flag and _get_field(trial, "verified", False) is not True:
        return 0.0
    raw_score = _get_field(trial, "score", 0.0)
    if isinstance(raw_score, bool):
        return 0.0
    try:
        score = float(raw_score)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(score) or score <= 0.0:
        return 0.0
    return score


def extract_trial_exclusive_usage(
    trial: Any,
) -> tuple[dict[str, int] | None, dict[str, int], str]:
    """Extract (exclusive_usage_or_none, raw_observed_counts, status_reason).

    Enforces a strict allowlist on ``token_usage_observation``:
    * ``input`` / ``cache`` counts are accepted as exclusive ONLY when
      ``token_usage_observation`` is a mapping with ``schema == USAGE_SCHEMA``
      and ``status == "complete"`` (otherwise ``input`` may be legacy inclusive).
    * When ``token_usage_observation`` is present with any other schema or
      non-complete status, extraction fails closed even if ``uncached_input``
      is present.
    """
    raw_usage = _get_field(trial, "token_usage")
    if not isinstance(raw_usage, Mapping):
        raw_usage = {}

    raw_observed: dict[str, int] = {}
    for key, val in raw_usage.items():
        valid = _valid_nonnegative_int(val)
        if valid is not None:
            raw_observed[str(key)] = valid

    # Reject conflicting aliases if both forms were supplied.
    if (
        "uncached_input" in raw_usage
        and "input" in raw_usage
        and raw_usage.get("uncached_input") != raw_usage.get("input")
    ):
        return None, raw_observed, "conflicting_input_usage"
    if (
        "cached_input" in raw_usage
        and "cache" in raw_usage
        and raw_usage.get("cached_input") != raw_usage.get("cache")
    ):
        return None, raw_observed, "conflicting_cache_usage"

    metadata = _get_field(trial, "metadata")
    has_obs = isinstance(metadata, Mapping) and "token_usage_observation" in metadata
    obs = metadata.get("token_usage_observation") if has_obs else None
    obs_v1_complete = (
        isinstance(obs, Mapping)
        and obs.get("schema") == USAGE_SCHEMA
        and obs.get("status") == "complete"
        and not obs.get("unknown_fields")
    )

    if has_obs and not obs_v1_complete:
        if not isinstance(obs, Mapping):
            return None, raw_observed, "legacy_or_mixed_schema"
        obs_schema = obs.get("schema")
        obs_status = obs.get("status")
        if obs_schema != USAGE_SCHEMA or obs_status == "legacy_or_mixed":
            return None, raw_observed, "legacy_or_mixed_schema"
        return None, raw_observed, "missing_cache_breakdown"

    has_explicit_exclusive = (
        "uncached_input" in raw_usage and "cached_input" in raw_usage
    )
    if not obs_v1_complete and not has_explicit_exclusive:
        if "input" in raw_usage or "cache" in raw_usage:
            return None, raw_observed, "legacy_or_mixed_schema"
        return None, raw_observed, "missing_cache_breakdown"

    uncached = (
        _valid_nonnegative_int(raw_usage.get("uncached_input"))
        if "uncached_input" in raw_usage
        else _valid_nonnegative_int(raw_usage.get("input"))
    )
    cached = (
        _valid_nonnegative_int(raw_usage.get("cached_input"))
        if "cached_input" in raw_usage
        else _valid_nonnegative_int(raw_usage.get("cache"))
    )
    output = _valid_nonnegative_int(raw_usage.get("output"))

    if uncached is None or cached is None or output is None:
        return None, raw_observed, "missing_cache_breakdown"

    return (
        {
            "uncached_input": uncached,
            "cached_input": cached,
            "output": output,
        },
        raw_observed,
        "complete",
    )


def compute_ratio_of_totals_efficiency(
    trials: Iterable[Any],
    *,
    token_weights: (
        TokenWeightSchedule | Mapping[str, Any] | tuple[float, float, float] | None
    ) = None,
    rate_card: PriceRateCard | Mapping[str, Any] | tuple[float, float, float] | None = None,
    strict_verified_flag: bool = True,
    exclude_finalized_infrastructure: bool = True,
) -> SuiteEfficiencyMetrics:
    """Compute Ratio-of-Totals efficiency W / sum(c_k) across all scheduled runs.

    * Failed, timed-out, errored, unverified, and 0-score runs contribute 0.0 to
      numerator W and 100% of their consumed tokens/cost to the denominator.
    * When cache-read breakdowns are absent on any scheduled run, or when token
      weights / price rate cards are unconfigured, weighted/cost fields stay
      ``None`` while raw observed token subtotals are preserved honestly.
    """
    weights = coerce_token_weight_schedule(token_weights)
    prices = coerce_price_rate_card(rate_card)

    all_trials = list(trials)
    total_runs = len(all_trials)
    scheduled: list[Any] = []
    infra_excluded = 0
    for trial in all_trials:
        if exclude_finalized_infrastructure and trial_is_infrastructure_failure(trial):
            infra_excluded += 1
            continue
        scheduled.append(trial)

    scheduled_runs = len(scheduled)
    if scheduled_runs == 0:
        return SuiteEfficiencyMetrics(
            total_runs=total_runs,
            infrastructure_excluded_runs=infra_excluded,
            scheduled_runs=0,
            zero_value_scheduled_runs=0,
            verified_value_total=0.0,
            suite_quality=0.0,
            cache_breakdown_complete=False,
            cache_breakdown_status="empty_suite",
            tau_accounting_status="unconfigured" if weights is None else "empty_suite",
            cost_accounting_status="unconfigured" if prices is None else "empty_suite",
            currency=prices.currency if prices is not None else None,
        )

    verified_value_total = 0.0
    zero_value_runs = 0
    raw_observed_totals: dict[str, int] = {}
    known_trial_counts: dict[str, int] = {}
    exclusive_per_trial: list[dict[str, int]] = []
    breakdown_failures: list[str] = []

    for trial in scheduled:
        val = trial_verified_value(trial, strict_verified_flag=strict_verified_flag)
        verified_value_total += val
        if val <= 0.0:
            zero_value_runs += 1

        exclusive, raw_obs, reason = extract_trial_exclusive_usage(trial)
        for field_name, field_count in raw_obs.items():
            raw_observed_totals[field_name] = raw_observed_totals.get(field_name, 0) + field_count
            known_trial_counts[field_name] = known_trial_counts.get(field_name, 0) + 1
        if exclusive is not None:
            exclusive_per_trial.append(exclusive)
        else:
            breakdown_failures.append(reason)

    suite_quality = verified_value_total / scheduled_runs
    cache_breakdown_complete = len(exclusive_per_trial) == scheduled_runs and not breakdown_failures
    if cache_breakdown_complete:
        cache_status = "complete"
        sum_u = sum(item["uncached_input"] for item in exclusive_per_trial)
        sum_c = sum(item["cached_input"] for item in exclusive_per_trial)
        sum_o = sum(item["output"] for item in exclusive_per_trial)
        exact_exclusive: dict[str, int] | None = {
            "uncached_input": sum_u,
            "cached_input": sum_c,
            "output": sum_o,
            "total_tokens": sum_u + sum_c + sum_o,
        }
    else:
        cache_status = (
            "legacy_or_mixed_schema"
            if "legacy_or_mixed_schema" in breakdown_failures
            else breakdown_failures[0]
        )
        exact_exclusive = None

    weighted_tau: float | None = None
    eta_tau: float | None = None
    if weights is None:
        tau_status = "unconfigured"
    elif not cache_breakdown_complete or exact_exclusive is None:
        tau_status = cache_status
    else:
        tau_status = "complete"
        weighted_tau = (
            weights.alpha_u * exact_exclusive["uncached_input"]
            + weights.alpha_c * exact_exclusive["cached_input"]
            + weights.alpha_o * exact_exclusive["output"]
        )
        eta_tau = (verified_value_total / weighted_tau) if weighted_tau > 0.0 else None

    price_cost: float | None = None
    eta_cost: float | None = None
    if prices is None:
        cost_status = "unconfigured"
    elif not cache_breakdown_complete or exact_exclusive is None:
        cost_status = cache_status
    else:
        cost_status = "complete"
        price_cost = (
            prices.p_u * exact_exclusive["uncached_input"]
            + prices.p_c * exact_exclusive["cached_input"]
            + prices.p_o * exact_exclusive["output"]
        ) / float(prices.per_tokens)
        eta_cost = (verified_value_total / price_cost) if price_cost > 0.0 else None

    return SuiteEfficiencyMetrics(
        total_runs=total_runs,
        infrastructure_excluded_runs=infra_excluded,
        scheduled_runs=scheduled_runs,
        zero_value_scheduled_runs=zero_value_runs,
        verified_value_total=verified_value_total,
        suite_quality=suite_quality,
        raw_observed_tokens=raw_observed_totals,
        known_trial_counts=known_trial_counts,
        cache_breakdown_complete=cache_breakdown_complete,
        cache_breakdown_status=cache_status,
        exact_exclusive_tokens=exact_exclusive,
        weighted_token_cost=weighted_tau,
        tau_accounting_status=tau_status,
        eta_tau=eta_tau,
        price_weighted_cost=price_cost,
        cost_accounting_status=cost_status,
        eta_cost=eta_cost,
        currency=prices.currency if prices is not None else None,
    )
