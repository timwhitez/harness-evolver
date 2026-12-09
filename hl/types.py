"""Shared types with finalized infrastructure score attribution and efficiency/transfer models.

PR #39 owns evidence validation and persists one versioned final decision. Issue
#21 narrows scoring to consume only that decision: generic Worker/process
timeouts remain in the denominator, and stale phase/flag fields cannot exclude a
trial independently. Issue #173 adds Ratio-of-Totals efficiency accounting,
pre-registered non-inferiority promotion decisions, and cross-model transfer tags.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from hl import _types_issue21_base as _base

for _name, _value in vars(_base).items():
    if not (_name.startswith("__") and _name.endswith("__")):
        globals().setdefault(_name, _value)


# Retained as a public compatibility constant for callers that display known
# infrastructure phases. It is deliberately *not* used to infer exclusion.
INFRASTRUCTURE_TIMEOUT_PHASES = frozenset(
    {
        "environment_start",
        "environment_build",
        "verifier_runtime_prepare",
    }
)

_INFRA_ATTRIBUTION_POLICY = "phase_owned_evidence_v2"


def trial_is_infrastructure_failure(trial: Any) -> bool:
    """Return only PR #39's finalized, provenance-checked exclusion decision."""
    if isinstance(trial, Mapping):
        verified = trial.get("verified", False)
        raw_metadata = trial.get("metadata")
    else:
        verified = getattr(trial, "verified", False)
        raw_metadata = getattr(trial, "metadata", None)

    if bool(verified):
        return False

    metadata = raw_metadata if isinstance(raw_metadata, Mapping) else {}
    return (
        metadata.get("infra_attribution_finalized") is True
        and metadata.get("infra_attribution_policy") == _INFRA_ATTRIBUTION_POLICY
        and metadata.get("infra_error_detected") is True
        and metadata.get("score_exclusion_reason") == "infrastructure_error"
    )


def _validate_nonnegative_finite(value: Any, field_name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a non-negative finite number, not bool")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a non-negative finite number") from exc
    if not math.isfinite(parsed) or parsed < 0.0:
        raise ValueError(f"{field_name} must be finite and >= 0")
    return parsed


class TokenWeightSchedule(BaseModel):
    """Explicit token weights (alpha_u, alpha_c, alpha_o) for weighted token cost tau."""

    alpha_u: float
    alpha_c: float
    alpha_o: float

    @model_validator(mode="before")
    @classmethod
    def _normalize_aliases(cls, data: Any) -> Any:
        if isinstance(data, (tuple, list)) and len(data) == 3:
            return {"alpha_u": data[0], "alpha_c": data[1], "alpha_o": data[2]}
        if isinstance(data, dict):
            out = dict(data)
            if "alpha_u" not in out and "alpha_uncached_input" in out:
                out["alpha_u"] = out["alpha_uncached_input"]
            if "alpha_c" not in out and "alpha_cached_input" in out:
                out["alpha_c"] = out["alpha_cached_input"]
            if "alpha_o" not in out and "alpha_output" in out:
                out["alpha_o"] = out["alpha_output"]
            return out
        return data

    @field_validator("alpha_u", "alpha_c", "alpha_o", mode="before")
    @classmethod
    def _check_weight(cls, value: Any, info: Any) -> float:
        return _validate_nonnegative_finite(value, str(info.field_name))


class PriceRateCard(BaseModel):
    """Explicit rate schedule (p_u, p_c, p_o) for price-weighted cost C_cost."""

    p_u: float
    p_c: float
    p_o: float
    per_tokens: int = Field(default=1, ge=1)
    currency: str = "USD"

    @model_validator(mode="before")
    @classmethod
    def _normalize_aliases(cls, data: Any) -> Any:
        if isinstance(data, (tuple, list)) and len(data) == 3:
            return {"p_u": data[0], "p_c": data[1], "p_o": data[2]}
        if isinstance(data, dict):
            out = dict(data)
            if "p_u" not in out and "price_uncached_input" in out:
                out["p_u"] = out["price_uncached_input"]
            if "p_c" not in out and "price_cached_input" in out:
                out["p_c"] = out["price_cached_input"]
            if "p_o" not in out and "price_output" in out:
                out["p_o"] = out["price_output"]
            return out
        return data

    @field_validator("p_u", "p_c", "p_o", mode="before")
    @classmethod
    def _check_price(cls, value: Any, info: Any) -> float:
        return _validate_nonnegative_finite(value, str(info.field_name))

    @field_validator("per_tokens", mode="before")
    @classmethod
    def _check_per_tokens(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("per_tokens must be an integer >= 1")
        return value


class SuiteEfficiencyMetrics(BaseModel):
    """Suite-level Ratio-of-Totals efficiency W / sum(c_k) with honest accounting."""

    total_runs: int = 0
    infrastructure_excluded_runs: int = 0
    scheduled_runs: int = 0
    zero_value_scheduled_runs: int = 0
    verified_value_total: float = 0.0
    suite_quality: float = 0.0
    raw_observed_tokens: dict[str, int] = Field(default_factory=dict)
    known_trial_counts: dict[str, int] = Field(default_factory=dict)
    cache_breakdown_complete: bool = False
    cache_breakdown_status: str = "empty_suite"
    exact_exclusive_tokens: dict[str, int] | None = None
    weighted_token_cost: float | None = None
    tau_accounting_status: str = "unconfigured"
    eta_tau: float | None = None
    price_weighted_cost: float | None = None
    cost_accounting_status: str = "unconfigured"
    eta_cost: float | None = None
    currency: str | None = None


class PromotionClassification(StrEnum):
    PROMOTED_EFFICIENCY = "promoted_efficiency"
    COST_QUALITY_TRADEOFF = "cost_quality_tradeoff"
    REJECTED_QUALITY_REGRESSION = "rejected_quality_regression"
    REJECTED_COST_INFLATION = "rejected_cost_inflation"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class NonInferiorityGateConfig(BaseModel):
    """Pre-registered non-inferiority quality gate configuration."""

    epsilon: float = Field(default=0.02, ge=0.0)
    confidence_level: float = Field(default=0.95, gt=0.0, lt=1.0)
    bootstrap_resamples: int = Field(default=2000, ge=100)
    seed: int = 0
    cost_metric: str = "auto"
    min_tradeoff_quality_gain: float | None = Field(default=None, ge=0.0)

    @field_validator("epsilon", mode="before")
    @classmethod
    def _check_epsilon(cls, value: Any) -> float:
        return _validate_nonnegative_finite(value, "epsilon")


class PairedBootstrapInterval(BaseModel):
    """Paired task-bootstrap confidence interval for Q(h_1) - Q(h_0)."""

    point_estimate: float
    ci_lower: float
    ci_upper: float
    confidence_level: float
    resamples: int
    seed: int
    paired_tasks: int


class CandidatePromotionDecision(BaseModel):
    """Outcome of Ratio-of-Totals efficiency promotion under non-inferiority gate."""

    promoted: bool
    classification: PromotionClassification
    non_inferiority_passed: bool
    epsilon: float
    cost_metric_used: str | None = None
    paired_tasks: int = 0
    baseline_quality: float = 0.0
    candidate_quality: float = 0.0
    quality_delta: float = 0.0
    quality_bootstrap_ci: PairedBootstrapInterval | None = None
    baseline_cost: float | None = None
    candidate_cost: float | None = None
    cost_delta: float | None = None
    baseline_efficiency: float | None = None
    candidate_efficiency: float | None = None
    efficiency_ratio: float | None = None
    baseline_metrics: SuiteEfficiencyMetrics = Field(default_factory=SuiteEfficiencyMetrics)
    candidate_metrics: SuiteEfficiencyMetrics = Field(default_factory=SuiteEfficiencyMetrics)
    reasons: list[str] = Field(default_factory=list)


class CrossModelTransferTag(StrEnum):
    MODEL_SPECIFIC_SHIM = "model_specific_shim"
    PERSISTENT_GAIN = "persistent_gain"
    STRONG_MODEL_ONLY_GAIN = "strong_model_only_gain"
    NO_CROSS_MODEL_GAIN = "no_cross_model_gain"
    INSUFFICIENT_COMPARABILITY = "insufficient_comparability"


class CrossModelTransferEvaluation(BaseModel):
    """Cross-model generational survival / interaction evaluation (I_k)."""

    tag: CrossModelTransferTag
    retire_on_model_upgrade: bool
    comparability_valid: bool
    metric_used: str | None = None
    flash_model_scope: str = ""
    strong_model_scope: str = ""
    flash_baseline_metric: float | None = None
    flash_candidate_metric: float | None = None
    strong_baseline_metric: float | None = None
    strong_candidate_metric: float | None = None
    gain_flash: float | None = None
    gain_strong: float | None = None
    interaction_ratio_ik: float | None = None
    excess_gain_retention: float | None = None
    comparability_reasons: list[str] = Field(default_factory=list)


_base.INFRASTRUCTURE_TIMEOUT_PHASES = INFRASTRUCTURE_TIMEOUT_PHASES
_base.trial_is_infrastructure_failure = trial_is_infrastructure_failure
_base.TokenWeightSchedule = TokenWeightSchedule
_base.PriceRateCard = PriceRateCard
_base.SuiteEfficiencyMetrics = SuiteEfficiencyMetrics
_base.PromotionClassification = PromotionClassification
_base.NonInferiorityGateConfig = NonInferiorityGateConfig
_base.PairedBootstrapInterval = PairedBootstrapInterval
_base.CandidatePromotionDecision = CandidatePromotionDecision
_base.CrossModelTransferTag = CrossModelTransferTag
_base.CrossModelTransferEvaluation = CrossModelTransferEvaluation
