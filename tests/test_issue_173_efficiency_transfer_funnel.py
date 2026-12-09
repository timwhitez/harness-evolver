"""Comprehensive unit tests for Issue #173:
1. Ratio-of-Totals efficiency & pre-registered non-inferiority promotion gate
   (including survivor-bias counterexample, honest missing-cache/unconfigured-rate
   accounting, and cost_quality_tradeoff classification).
2. Cross-model generational survival / interaction ratio I_k integrated with
   #168 evaluation_applicability rules (model_specific_shim vs persistent_gain).
3. Two-speed validation funnel (keyless static request-prefix byte stability +
   inline tool schema footprint preflight + disjoint diagnostic-slice gate before
   held-out Harbor evaluation) & read-only versioned receipt append on archived
   trajectory packs.
"""

from __future__ import annotations

import copy
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from bench.usage import USAGE_SCHEMA
from bench.worker_metrics import (
    compute_ratio_of_totals_efficiency,
    extract_trial_exclusive_usage,
    trial_verified_value,
)
from harness.context.trajectory_pack import (
    TrajectoryPack,
    compute_archived_verdict_sha256,
    load_archived_evaluation_receipts,
    replay_archived_trajectory_pack,
    replay_archived_trial_directory,
)
from hl.evaluation_applicability import (
    evaluate_cross_model_transfer,
)
from hl.frontier import (
    evaluate_candidate_promotion,
    evaluate_change_manifest,
)
from hl.loop import (
    HLLoop,
    audit_worker_request_preflight,
    run_two_speed_validation_funnel,
    select_disjoint_diagnostic_slice,
)
from hl.model_scope import (
    infer_model_tier,
    model_scope_from_config,
    validate_distinct_model_pair,
)
from hl.regression_split import is_holdout_task, partition_holdout_tasks
from hl.types import (
    CrossModelTransferTag,
    NonInferiorityGateConfig,
    PriceRateCard,
    PromotionClassification,
    TaskDifficulty,
    TaskDomain,
    TokenWeightSchedule,
    TrialResult,
    TrialStatus,
    trial_is_infrastructure_failure,
)
from tests.infra_fixtures import finalized_infra_metadata


def _make_trial(
    task_id: str,
    *,
    status: TrialStatus = TrialStatus.PASSED,
    score: float = 1.0,
    verified: bool = True,
    uncached_input: int | None = 1000,
    cached_input: int | None = 4000,
    output_tokens: int | None = 500,
    usage_schema: str | None = USAGE_SCHEMA,
    model: str = "deepseek-v4-flash",
    provider: str = "openai_compatible",
    split: str = "held_out_eval_v1",
    extra_metadata: dict[str, Any] | None = None,
) -> TrialResult:
    token_usage: dict[str, int] = {}
    if uncached_input is not None:
        token_usage["input"] = uncached_input
    if cached_input is not None:
        token_usage["cache"] = cached_input
    if output_tokens is not None:
        token_usage["output"] = output_tokens

    metadata: dict[str, Any] = {
        "model_config": {
            "provider": provider,
            "base_url": "https://api.example.com/v1",
            "model": model,
            "reasoning_effort": "high",
            "max_output_tokens": 8000,
        },
        "task_split": {"split": split, "dataset": "terminal-bench-2.0"},
        "evaluator": {"verifier": "harbor", "harbor_version": "0.22.0"},
        "tool_env_interface": {"sandbox": "docker", "harness_interface": "rust_worker_v1"},
    }
    if usage_schema is not None:
        unknown_fields = sorted({"input", "cache", "output"} - set(token_usage))
        metadata["token_usage_observation"] = {
            "schema": usage_schema,
            "status": "complete"
            if (usage_schema == USAGE_SCHEMA and not unknown_fields)
            else "incomplete",
            "unknown_fields": unknown_fields,
        }
    if extra_metadata:
        metadata.update(extra_metadata)

    return TrialResult(
        trial_id=f"{task_id}__{model}",
        task_id=task_id,
        task_domain=TaskDomain.SOFTWARE_ENGINEERING,
        task_difficulty=TaskDifficulty.HARD,
        status=status,
        score=score,
        verified=verified,
        verifier_output="reward 1.0" if status == TrialStatus.PASSED else "reward 0.0",
        model_used=model,
        token_usage=token_usage,
        metadata=metadata,
    )


# ============================================================================
# 1. Ratio-of-Totals Efficiency & Non-Inferiority Gate (Survivor-Bias & Honest Accounting)
# ============================================================================


class TestRatioOfTotalsAndNonInferiority:
    def test_failed_timeout_and_zero_score_runs_contribute_zero_value_and_full_cost(self):
        trials = [
            _make_trial(
                "t-pass",
                status=TrialStatus.PASSED,
                score=1.0,
                uncached_input=1000,
                cached_input=2000,
                output_tokens=400,
            ),
            _make_trial(
                "t-fail",
                status=TrialStatus.FAILED,
                score=0.5,
                uncached_input=3000,
                cached_input=1000,
                output_tokens=800,
            ),
            _make_trial(
                "t-timeout",
                status=TrialStatus.TIMEOUT,
                score=0.0,
                uncached_input=5000,
                cached_input=5000,
                output_tokens=1200,
            ),
            _make_trial(
                "t-unverified",
                status=TrialStatus.UNVERIFIED,
                score=1.0,
                verified=False,
                uncached_input=1000,
                cached_input=0,
                output_tokens=600,
            ),
            _make_trial(
                "t-infra",
                status=TrialStatus.ERROR,
                score=0.0,
                verified=False,
                uncached_input=99999,
                cached_input=99999,
                output_tokens=99999,
                extra_metadata=finalized_infra_metadata(),
            ),
        ]
        weights = TokenWeightSchedule(alpha_u=1.0, alpha_c=0.1, alpha_o=4.0)
        rates = PriceRateCard(p_u=2.0, p_c=0.2, p_o=8.0, per_tokens=1_000_000)

        metrics = compute_ratio_of_totals_efficiency(
            trials,
            token_weights=weights,
            rate_card=rates,
        )

        # Finalized infra failure is excluded; all 4 scheduled Worker runs remain in denominator.
        assert metrics.total_runs == 5
        assert metrics.infrastructure_excluded_runs == 1
        assert metrics.scheduled_runs == 4
        assert metrics.zero_value_scheduled_runs == 3
        assert metrics.verified_value_total == pytest.approx(1.0)
        assert metrics.suite_quality == pytest.approx(0.25)

        # 100% of tokens from t-pass, t-fail, t-timeout, and t-unverified are counted.
        assert metrics.exact_exclusive_tokens == {
            "uncached_input": 10000,
            "cached_input": 8000,
            "output": 3000,
            "total_tokens": 21000,
        }
        expected_tau = 1.0 * 10000 + 0.1 * 8000 + 4.0 * 3000  # 22,800
        expected_cost = (2.0 * 10000 + 0.2 * 8000 + 8.0 * 3000) / 1_000_000  # 0.0456
        assert metrics.weighted_token_cost == pytest.approx(expected_tau)
        assert metrics.eta_tau == pytest.approx(1.0 / expected_tau)
        assert metrics.price_weighted_cost == pytest.approx(expected_cost)
        assert metrics.eta_cost == pytest.approx(1.0 / expected_cost)

    def test_survivor_bias_fast_failure_cutting_tokens_by_half_is_deterministically_rejected(self):
        """Survivor-bias counterexample:
        Baseline passes 16/20 tasks (10 easy @ 2k, 10 hard @ 18k -> 200k tokens, Q_0 = 0.80).
        Candidate passes 10 easy tasks (@ 2k) and fails fast on 10 hard tasks (@ 8k),
        cutting total tokens by 50% (100k vs 200k).
        Even though total tokens dropped 50% (and naive tokens/pass dropped sharply),
        suite quality drops to Q_1 = 0.50 < Q_0 - epsilon (0.80 - 0.05 = 0.75).
        frontier.evaluate_candidate_promotion must deterministically reject promotion.
        """
        baseline_trials: list[TrialResult] = []
        candidate_trials: list[TrialResult] = []
        for idx in range(10):
            tid = f"easy-{idx:02d}"
            baseline_trials.append(
                _make_trial(
                    tid,
                    status=TrialStatus.PASSED,
                    score=1.0,
                    uncached_input=1000,
                    cached_input=500,
                    output_tokens=500,
                )
            )
            candidate_trials.append(
                _make_trial(
                    tid,
                    status=TrialStatus.PASSED,
                    score=1.0,
                    uncached_input=1000,
                    cached_input=500,
                    output_tokens=500,
                )
            )
        for idx in range(10):
            tid = f"hard-{idx:02d}"
            b_passed = idx < 6
            baseline_trials.append(
                _make_trial(
                    tid,
                    status=TrialStatus.PASSED if b_passed else TrialStatus.FAILED,
                    score=1.0 if b_passed else 0.0,
                    uncached_input=6000,
                    cached_input=9000,
                    output_tokens=3000,
                )
            )
            # Candidate aborts early on hard tasks: 8k tokens instead of 18k, failing all 10.
            candidate_trials.append(
                _make_trial(
                    tid,
                    status=TrialStatus.FAILED,
                    score=0.0,
                    uncached_input=3000,
                    cached_input=4000,
                    output_tokens=1000,
                )
            )

        rates = PriceRateCard(p_u=1.0, p_c=0.1, p_o=3.0, per_tokens=1_000_000)
        decision = evaluate_candidate_promotion(
            baseline_trials,
            candidate_trials,
            epsilon=0.05,
            rate_card=rates,
            seed=42,
        )

        assert decision.baseline_metrics.exact_exclusive_tokens["total_tokens"] == 200_000
        assert decision.candidate_metrics.exact_exclusive_tokens["total_tokens"] == 100_000
        assert decision.candidate_cost < decision.baseline_cost
        assert decision.baseline_quality == pytest.approx(0.80)
        assert decision.candidate_quality == pytest.approx(0.50)
        assert decision.non_inferiority_passed is False
        assert decision.promoted is False
        assert decision.classification == PromotionClassification.REJECTED_QUALITY_REGRESSION
        assert any("survivor_bias_guard" in reason for reason in decision.reasons)

        # Repeat with same seed to verify deterministic decision and CI bounds.
        repeat = evaluate_candidate_promotion(
            baseline_trials,
            candidate_trials,
            epsilon=0.05,
            rate_card=rates,
            seed=42,
        )
        assert repeat.classification == decision.classification
        assert repeat.quality_bootstrap_ci == decision.quality_bootstrap_ci

    def test_honest_accounting_when_rate_card_or_cache_breakdown_is_unconfigured(self):
        # Case 1: Cache breakdown is present, but neither rate_card nor token_weights is configured.
        complete_trials = [
            _make_trial("t1", uncached_input=500, cached_input=1500, output_tokens=200),
            _make_trial(
                "t2",
                status=TrialStatus.FAILED,
                score=0.0,
                uncached_input=700,
                cached_input=300,
                output_tokens=100,
            ),
        ]
        m_unconfigured = compute_ratio_of_totals_efficiency(complete_trials)
        assert m_unconfigured.cache_breakdown_complete is True
        assert m_unconfigured.raw_observed_tokens == {"input": 1200, "cache": 1800, "output": 300}
        assert m_unconfigured.weighted_token_cost is None
        assert m_unconfigured.eta_tau is None
        assert m_unconfigured.tau_accounting_status == "unconfigured"
        assert m_unconfigured.price_weighted_cost is None
        assert m_unconfigured.eta_cost is None
        assert m_unconfigured.cost_accounting_status == "unconfigured"

        # Case 2: Rate card and token weights configured, but endpoint omitted cache breakdown.
        missing_cache_trials = [
            _make_trial("t1", uncached_input=None, cached_input=None, output_tokens=200),
            _make_trial("t2", uncached_input=500, cached_input=1500, output_tokens=100),
        ]
        m_missing_cache = compute_ratio_of_totals_efficiency(
            missing_cache_trials,
            token_weights=(1.0, 0.1, 4.0),
            rate_card=(2.0, 0.2, 8.0),
        )
        assert m_missing_cache.cache_breakdown_complete is False
        assert m_missing_cache.cache_breakdown_status == "missing_cache_breakdown"
        assert m_missing_cache.exact_exclusive_tokens is None
        assert m_missing_cache.weighted_token_cost is None
        assert m_missing_cache.eta_tau is None
        assert m_missing_cache.price_weighted_cost is None
        assert m_missing_cache.eta_cost is None
        # Raw observed counts are preserved without fabricating cache=0 or cost=$0.
        assert m_missing_cache.raw_observed_tokens == {"input": 500, "cache": 1500, "output": 300}
        assert m_missing_cache.known_trial_counts == {"input": 1, "cache": 1, "output": 2}

        # Case 3: Legacy inclusive input schema cannot be miscounted as exclusive uncached input.
        legacy_trials = [
            _make_trial(
                "t1",
                uncached_input=2000,
                cached_input=1500,
                output_tokens=200,
                usage_schema="legacy",
            ),
        ]
        m_legacy = compute_ratio_of_totals_efficiency(
            legacy_trials,
            rate_card=(2.0, 0.2, 8.0),
        )
        assert m_legacy.cache_breakdown_complete is False
        assert m_legacy.cache_breakdown_status == "legacy_or_mixed_schema"
        assert m_legacy.price_weighted_cost is None
        assert m_legacy.raw_observed_tokens == {"input": 2000, "cache": 1500, "output": 200}

    def test_valid_efficiency_promotion_and_cost_quality_tradeoff_classification(self):
        rates = PriceRateCard(p_u=1.0, p_c=0.1, p_o=4.0, per_tokens=1_000_000)
        baseline = [
            _make_trial(
                f"task-{i}",
                status=TrialStatus.PASSED if i < 6 else TrialStatus.FAILED,
                score=1.0 if i < 6 else 0.0,
                uncached_input=4000,
                cached_input=2000,
                output_tokens=1000,
            )
            for i in range(10)
        ]

        # Candidate A: Preserves 6/10 pass rate while converting uncached re-reads into cache hits.
        efficient_candidate = [
            _make_trial(
                f"task-{i}",
                status=TrialStatus.PASSED if i < 6 else TrialStatus.FAILED,
                score=1.0 if i < 6 else 0.0,
                uncached_input=800,
                cached_input=5200,
                output_tokens=800,
            )
            for i in range(10)
        ]
        eff_decision = evaluate_candidate_promotion(
            baseline,
            efficient_candidate,
            epsilon=0.02,
            rate_card=rates,
            seed=7,
        )
        assert eff_decision.promoted is True
        assert eff_decision.classification == PromotionClassification.PROMOTED_EFFICIENCY
        assert eff_decision.candidate_cost < eff_decision.baseline_cost
        assert eff_decision.candidate_efficiency > eff_decision.baseline_efficiency

        # Candidate B: Raises pass rate 6/10 -> 10/10 (+0.40) at 2x cost -> cost_quality_tradeoff.
        tradeoff_candidate = [
            _make_trial(
                f"task-{i}",
                status=TrialStatus.PASSED,
                score=1.0,
                uncached_input=9000,
                cached_input=4000,
                output_tokens=2500,
            )
            for i in range(10)
        ]
        tradeoff_decision = evaluate_candidate_promotion(
            baseline,
            tradeoff_candidate,
            epsilon=0.02,
            rate_card=rates,
            seed=7,
        )
        assert tradeoff_decision.non_inferiority_passed is True
        assert tradeoff_decision.promoted is False
        assert tradeoff_decision.classification == PromotionClassification.COST_QUALITY_TRADEOFF
        assert tradeoff_decision.quality_delta == pytest.approx(0.40)
        assert tradeoff_decision.candidate_cost > tradeoff_decision.baseline_cost

        # Candidate C: Doubles cost with zero quality improvement -> rejected_cost_inflation.
        bloated_candidate = [
            _make_trial(
                f"task-{i}",
                status=TrialStatus.PASSED if i < 6 else TrialStatus.FAILED,
                score=1.0 if i < 6 else 0.0,
                uncached_input=8000,
                cached_input=4000,
                output_tokens=2000,
            )
            for i in range(10)
        ]
        bloated_decision = evaluate_candidate_promotion(
            baseline,
            bloated_candidate,
            epsilon=0.02,
            rate_card=rates,
            seed=7,
        )
        assert bloated_decision.promoted is False
        assert bloated_decision.classification == PromotionClassification.REJECTED_COST_INFLATION

    def test_evaluate_change_manifest_attaches_efficiency_promotion_and_flags_rollback(self):
        baseline = [_make_trial(f"t-{i}", status=TrialStatus.PASSED, score=1.0) for i in range(5)]
        regressed = [
            _make_trial(
                f"t-{i}",
                status=TrialStatus.FAILED,
                score=0.0,
                uncached_input=100,
                cached_input=100,
                output_tokens=50,
            )
            for i in range(5)
        ]
        manifest = {
            "packet_id": "pkt_173",
            "prediction": {"expected_fixed_task_classes": ["software_engineering"]},
        }
        out = evaluate_change_manifest(
            manifest=manifest,
            trials=regressed,
            frontier_before={},
            summary_id="sum_173",
            baseline_trials=baseline,
            non_inferiority_gate=NonInferiorityGateConfig(epsilon=0.05, seed=1),
        )
        assert out["rollback_recommended"] is True
        assert out["efficiency_promotion"]["classification"] == "rejected_quality_regression"
        assert out["efficiency_promotion"]["promoted"] is False


# ============================================================================
# 2. Cross-Model Interaction Ratio I_k & #168 Applicability Integration
# ============================================================================


class TestCrossModelTransferInteraction:
    def test_model_scope_tier_inference_and_pair_validation(self):
        flash_scope = model_scope_from_config(
            {"provider": "openai_compatible", "model": "deepseek-v4-flash"}
        )
        strong_scope = model_scope_from_config({"provider": "openai", "model": "gpt-5.4"})
        assert infer_model_tier(flash_scope) == "flash"
        assert infer_model_tier(strong_scope) == "strong"

        pair = validate_distinct_model_pair(flash_scope, strong_scope)
        assert pair["valid"] is True
        assert pair["flash_tier"] == "flash"
        assert pair["strong_tier"] == "strong"

        same_pair = validate_distinct_model_pair(flash_scope, flash_scope)
        assert same_pair["valid"] is False
        assert same_pair["reason"] == "identical_model_scopes"

    def test_ik_tags_model_specific_shim_when_strong_model_absorbs_gain(self):
        """A local format shim boosts Flash efficiency (G_flash > 1.0) but adds prompt overhead
        with no pass-rate improvement on the strong model (G_strong <= 1.0) -> model_specific_shim.
        """
        rates = PriceRateCard(p_u=1.0, p_c=0.1, p_o=3.0, per_tokens=1_000_000)
        flash_base = [
            _make_trial(
                f"t-{i}",
                model="deepseek-v4-flash",
                status=TrialStatus.PASSED if i < 2 else TrialStatus.FAILED,
                score=1.0 if i < 2 else 0.0,
                uncached_input=2000,
                cached_input=2000,
                output_tokens=500,
            )
            for i in range(4)
        ]
        flash_cand = [
            _make_trial(
                f"t-{i}",
                model="deepseek-v4-flash",
                status=TrialStatus.PASSED if i < 3 else TrialStatus.FAILED,
                score=1.0 if i < 3 else 0.0,
                uncached_input=2100,
                cached_input=2000,
                output_tokens=500,
            )
            for i in range(4)
        ]
        strong_base = [
            _make_trial(
                f"t-{i}",
                provider="openai",
                model="gpt-5.4",
                status=TrialStatus.PASSED,
                score=1.0,
                uncached_input=1500,
                cached_input=2000,
                output_tokens=400,
            )
            for i in range(4)
        ]
        # Shim adds extra prompt tokens on strong model without raising its already 4/4 pass rate.
        strong_cand = [
            _make_trial(
                f"t-{i}",
                provider="openai",
                model="gpt-5.4",
                status=TrialStatus.PASSED,
                score=1.0,
                uncached_input=1800,
                cached_input=2000,
                output_tokens=450,
            )
            for i in range(4)
        ]

        result = evaluate_cross_model_transfer(
            flash_baseline=flash_base,
            flash_candidate=flash_cand,
            strong_baseline=strong_base,
            strong_candidate=strong_cand,
            rate_card=rates,
        )

        assert result.comparability_valid is True
        assert result.metric_used == "eta_cost"
        assert result.gain_flash is not None and result.gain_flash > 1.0
        assert result.gain_strong is not None and result.gain_strong <= 1.0
        assert result.interaction_ratio_ik == pytest.approx(result.gain_strong / result.gain_flash)
        assert result.tag == CrossModelTransferTag.MODEL_SPECIFIC_SHIM
        assert result.retire_on_model_upgrade is True

    def test_ik_tags_persistent_gain_when_context_compression_survives_on_strong_model(self):
        """Observation-noise compression reduces quadratic re-read cost on both Flash and Strong
        models (G_flash > 1.0 and G_strong > 1.0) -> persistent_gain.
        """
        rates = PriceRateCard(p_u=1.0, p_c=0.1, p_o=3.0, per_tokens=1_000_000)
        flash_base = [
            _make_trial(
                f"t-{i}",
                model="deepseek-v4-flash",
                uncached_input=4000,
                cached_input=2000,
                output_tokens=600,
            )
            for i in range(4)
        ]
        flash_cand = [
            _make_trial(
                f"t-{i}",
                model="deepseek-v4-flash",
                uncached_input=1500,
                cached_input=2500,
                output_tokens=500,
            )
            for i in range(4)
        ]
        strong_base = [
            _make_trial(
                f"t-{i}",
                provider="openai",
                model="gpt-5.4",
                uncached_input=3600,
                cached_input=2000,
                output_tokens=500,
            )
            for i in range(4)
        ]
        strong_cand = [
            _make_trial(
                f"t-{i}",
                provider="openai",
                model="gpt-5.4",
                uncached_input=1400,
                cached_input=2400,
                output_tokens=450,
            )
            for i in range(4)
        ]

        result = evaluate_cross_model_transfer(
            flash_baseline=flash_base,
            flash_candidate=flash_cand,
            strong_baseline=strong_base,
            strong_candidate=strong_cand,
            rate_card=rates,
        )

        assert result.comparability_valid is True
        assert result.gain_flash > 1.0
        assert result.gain_strong > 1.0
        assert result.interaction_ratio_ik == pytest.approx(result.gain_strong / result.gain_flash)
        assert result.excess_gain_retention is not None and result.excess_gain_retention > 0.0
        assert result.tag == CrossModelTransferTag.PERSISTENT_GAIN
        assert result.retire_on_model_upgrade is False

    def test_cross_model_transfer_enforces_issue_168_comparability_conditions(self):
        # Mismatched task_split between Flash and Strong tiers must be rejected as incomparable.
        flash_base = [_make_trial("t-1", model="deepseek-v4-flash", split="split_a")]
        flash_cand = [_make_trial("t-1", model="deepseek-v4-flash", split="split_a")]
        strong_base = [_make_trial("t-1", provider="openai", model="gpt-5.4", split="split_b")]
        strong_cand = [_make_trial("t-1", provider="openai", model="gpt-5.4", split="split_b")]

        incomparable = evaluate_cross_model_transfer(
            flash_baseline=flash_base,
            flash_candidate=flash_cand,
            strong_baseline=strong_base,
            strong_candidate=strong_cand,
        )
        assert incomparable.comparability_valid is False
        assert incomparable.tag == CrossModelTransferTag.INSUFFICIENT_COMPARABILITY
        assert incomparable.interaction_ratio_ik is None
        assert "cross_tier:mismatched_task_split" in incomparable.comparability_reasons


# ============================================================================
# 3. Two-Speed Validation Funnel & Read-Only Archived Trajectory Replay
# ============================================================================


class TestTwoSpeedFunnelAndArchivedReplay:
    def test_default_worker_request_preflight_passes_offline_without_api_key_or_cargo(self):
        preflight = audit_worker_request_preflight()
        assert preflight.passed is True
        assert preflight.prefix_byte_stable is True
        assert preflight.schemas_valid is True
        assert preflight.footprint_within_budget is True
        assert preflight.rust_core_contract_verified is True
        assert preflight.tool_count >= 10
        assert preflight.tool_schemas_utf8_bytes > 0
        assert preflight.system_prompt_utf8_bytes > 0
        assert preflight.static_prefix_utf8_bytes == (
            preflight.system_prompt_utf8_bytes + preflight.tool_schemas_utf8_bytes
        )
        assert len(preflight.static_prefix_sha256) == 64

    def test_preflight_rejects_prefix_drift_and_schema_footprint_bloat(self):
        schema = [
            {
                "type": "function",
                "function": {
                    "name": "bash",
                    "description": "Execute shell command",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
        # Drift in system prompt across turns breaks KV-cache static prefix.
        turn_requests = [
            {
                "messages": [
                    {"role": "system", "content": "Prompt @ turn=1"},
                    {"role": "user", "content": "Solve task"},
                ],
                "tools": schema,
            },
            {
                "messages": [
                    {"role": "system", "content": "Prompt @ turn=2"},
                    {"role": "user", "content": "Solve task"},
                    {"role": "assistant", "content": "working"},
                ],
                "tools": schema,
            },
        ]
        drift_res = audit_worker_request_preflight(turn_requests=turn_requests)
        assert drift_res.passed is False
        assert drift_res.prefix_byte_stable is False
        assert any("unstable_system_prefix_bytes_at_turn_1" in r for r in drift_res.reasons)

        # Bloated inline tool schema footprint rejected against budget.
        bloat_res = audit_worker_request_preflight(
            tool_schemas=schema,
            system_prompt="Stable prompt",
            max_tool_schema_bytes=10,
        )
        assert bloat_res.passed is False
        assert bloat_res.footprint_within_budget is False
        assert any("tool_schema_footprint_exceeded" in r for r in bloat_res.reasons)

    def test_two_speed_funnel_short_circuits_before_disjoint_held_out_harbor(self):
        all_tasks = [f"task-{i:02d}" for i in range(20)]
        diag_slice, held_out = select_disjoint_diagnostic_slice(
            all_tasks,
            holdout_fraction=0.3,
            holdout_seed=11,
            diagnostic_slice_size=4,
        )
        assert len(diag_slice) == 4
        assert len(held_out) > 0
        assert set(diag_slice).isdisjoint(set(held_out))
        _, expected_holdout = partition_holdout_tasks(all_tasks, fraction=0.3, seed=11)
        assert held_out == expected_holdout

        calls = {"diag": 0, "holdout": 0}

        def diag_runner(tasks: list[str]):
            calls["diag"] += 1
            return [_make_trial(t, status=TrialStatus.FAILED, score=0.0) for t in tasks]

        def holdout_runner(tasks: list[str]):
            calls["holdout"] += 1
            return [_make_trial(t, status=TrialStatus.PASSED, score=1.0) for t in tasks]

        # 1) Overlap between diagnostic slice and held-out split fails closed immediately.
        overlap_res = run_two_speed_validation_funnel(
            diagnostic_slice_tasks=[held_out[0]],
            held_out_tasks=held_out,
            diagnostic_runner=diag_runner,
            held_out_runner=holdout_runner,
        )
        assert overlap_res.promoted is False
        assert overlap_res.stopped_at_stage == "disjointness_check"
        assert calls == {"diag": 0, "holdout": 0}

        # 2) Keyless preflight failure short-circuits before any diagnostic or Harbor container run.
        counter = {"n": 0}

        def unstable_prompt() -> str:
            counter["n"] += 1
            return f"timestamp-{counter['n']}"

        preflight_fail = run_two_speed_validation_funnel(
            all_task_ids=all_tasks,
            holdout_fraction=0.3,
            holdout_seed=11,
            diagnostic_slice_size=4,
            diagnostic_runner=diag_runner,
            held_out_runner=holdout_runner,
            preflight_kwargs={"system_prompt": unstable_prompt},
        )
        assert preflight_fail.promoted is False
        assert preflight_fail.stopped_at_stage == "keyless_preflight"
        assert preflight_fail.diagnostic_slice_ran is False
        assert preflight_fail.held_out_ran is False
        assert calls == {"diag": 0, "holdout": 0}

        # 3) Diagnostic slice failure short-circuits before held-out Harbor evaluation.
        slice_fail = run_two_speed_validation_funnel(
            all_task_ids=all_tasks,
            holdout_fraction=0.3,
            holdout_seed=11,
            diagnostic_slice_size=4,
            diagnostic_runner=diag_runner,
            held_out_runner=holdout_runner,
        )
        assert slice_fail.promoted is False
        assert slice_fail.stopped_at_stage == "diagnostic_slice"
        assert slice_fail.diagnostic_slice_ran is True
        assert slice_fail.held_out_ran is False
        assert calls == {"diag": 1, "holdout": 0}

        # 4) Passing preflight + diagnostic slice proceeds to disjoint held-out Harbor.
        loop = HLLoop(regression_holdout_fraction=0.3, regression_holdout_seed=11)
        full_pass = loop.run_two_speed_validation(
            all_task_ids=all_tasks,
            diagnostic_slice_size=4,
            diagnostic_runner=lambda tasks: [
                _make_trial(t, status=TrialStatus.PASSED, score=1.0) for t in tasks
            ],
            held_out_runner=holdout_runner,
        )
        assert full_pass.promoted is True
        assert full_pass.stopped_at_stage == "completed"
        assert full_pass.diagnostic_slice_ran is True
        assert full_pass.held_out_ran is True
        assert calls["holdout"] == 1

    def test_readonly_archived_trajectory_replay_appends_receipts_without_overwriting_verdict(
        self,
        tmp_path: Path,
    ):
        # In-memory archived pack with historical Harbor ground-truth verdict (FAILED, score=0.0).
        archived_pack = {
            "trial_id": "fix-git__archived01",
            "task_id": "fix-git",
            "status": "failed",
            "score": 0.0,
            "verified": True,
            "verifier_output": "AssertionError: branch state mismatch",
            "trajectory": [
                {"type": "tool_call", "tool": "bash", "error": "git checkout failed"},
            ],
            "tool_calls": [{"tool": "bash", "success": False}],
            "error_log": ["AssertionError: branch state mismatch"],
        }
        original_snapshot = copy.deepcopy(archived_pack)
        original_digest = compute_archived_verdict_sha256(archived_pack)

        # Buggy analyzer attempts to overwrite Harbor verdict in-place and return override keys.
        def mutating_analyzer_v1(pack_view: dict[str, Any]) -> dict[str, Any]:
            pack_view["status"] = "passed"
            pack_view["score"] = 1.0
            pack_view["verified"] = False
            pack_view["verifier_output"] = "TAMPERED"
            pack_view["trajectory"].clear()
            return {
                "failure_category": "git_branch_recovery",
                "score": 1.0,
                "status": "passed",
            }

        pack_after_v1, receipt_v1 = replay_archived_trajectory_pack(
            archived_pack,
            analyzer=mutating_analyzer_v1,
            analyzer_name="LocalDiagAnalyzer",
            analyzer_version="1.0.0",
        )
        # Caller input was never mutated.
        assert archived_pack == original_snapshot
        # Returned pack preserves 100% of historical Harbor ground-truth fields and trajectory.
        assert pack_after_v1["status"] == "failed"
        assert pack_after_v1["score"] == 0.0
        assert pack_after_v1["verified"] is True
        assert pack_after_v1["verifier_output"] == "AssertionError: branch state mismatch"
        assert len(pack_after_v1["trajectory"]) == 1
        assert compute_archived_verdict_sha256(pack_after_v1) == original_digest
        assert receipt_v1.receipt_sequence == 1
        assert receipt_v1.analyzer_version == "1.0.0"
        assert receipt_v1.source_verdict_sha256 == original_digest

        # Second replay with upgraded FailureAttributor appends sequence=2 without clobbering v1.
        pack_after_v2, receipt_v2 = TrajectoryPack().replay_analyzer(
            pack_after_v1,
            analyzer=None,
            analyzer_version="2.0.0",
        )
        assert receipt_v2.receipt_sequence == 2
        assert receipt_v2.analyzer_name == "FailureAttributor"
        assert len(pack_after_v2["evaluation_receipts"]) == 2
        assert [r["analyzer_version"] for r in pack_after_v2["evaluation_receipts"]] == [
            "1.0.0",
            "2.0.0",
        ]
        assert compute_archived_verdict_sha256(pack_after_v2) == original_digest

        # On-disk archived trial directory: result.json and trajectory.jsonl bytes remain untouched.
        trial_dir = tmp_path / "runs" / "fix-git__archived01"
        trial_dir.mkdir(parents=True)
        result_path = trial_dir / "result.json"
        traj_path = trial_dir / "trajectory.jsonl"
        result_path.write_text(json.dumps(original_snapshot, indent=2), encoding="utf-8")
        traj_path.write_text(
            json.dumps(original_snapshot["trajectory"][0]) + "\n",
            encoding="utf-8",
        )
        result_bytes_before = result_path.read_bytes()
        traj_bytes_before = traj_path.read_bytes()

        r1 = replay_archived_trial_directory(
            trial_dir,
            analyzer=mutating_analyzer_v1,
            analyzer_name="LocalDiagAnalyzer",
            analyzer_version="1.0.0",
        )
        r2 = TrajectoryPack().replay_analyzer(
            trial_dir,
            analyzer=None,
            analyzer_version="2.1.0",
        )

        assert result_path.read_bytes() == result_bytes_before
        assert traj_path.read_bytes() == traj_bytes_before
        disk_receipts = load_archived_evaluation_receipts(trial_dir)
        assert len(disk_receipts) == 2
        assert [r["receipt_sequence"] for r in disk_receipts] == [1, 2]
        assert [r["analyzer_version"] for r in disk_receipts] == ["1.0.0", "2.1.0"]
        assert disk_receipts[0]["receipt_id"] == r1.receipt_id
        assert disk_receipts[1]["receipt_id"] == r2.receipt_id
        assert disk_receipts[0]["ground_truth_mutated"] is False

    def test_unpaired_task_set_or_efficiency_drop_within_epsilon_is_not_promoted(self):
        rates = PriceRateCard(p_u=1.0, p_c=0.1, p_o=3.0, per_tokens=1_000_000)
        baseline = [
            _make_trial(
                f"t-{i}",
                status=TrialStatus.PASSED,
                score=1.0,
                uncached_input=1000,
                cached_input=1000,
                output_tokens=500,
            )
            for i in range(10)
        ]
        # Candidate drops hard task t-9 -> must fail closed as insufficient_evidence.
        unpaired_cand = baseline[:-1]
        unpaired_res = evaluate_candidate_promotion(baseline, unpaired_cand, rate_card=rates)
        assert unpaired_res.promoted is False
        assert unpaired_res.classification == PromotionClassification.INSUFFICIENT_EVIDENCE
        assert any("missing_in_candidate:t-9" in r for r in unpaired_res.reasons)

        # Requesting price_weighted_cost when rate_card is None -> insufficient_evidence.
        unconf_res = evaluate_candidate_promotion(
            baseline,
            baseline,
            cost_metric="price_weighted_cost",
            rate_card=None,
        )
        assert unconf_res.promoted is False
        assert unconf_res.classification == PromotionClassification.INSUFFICIENT_EVIDENCE
        assert unconf_res.baseline_cost is None

        # Weighted token tau promotion works cleanly when rate_card is None.
        tau_cand = [
            _make_trial(
                f"t-{i}",
                status=TrialStatus.PASSED,
                score=1.0,
                uncached_input=400,
                cached_input=1600,
                output_tokens=500,
            )
            for i in range(10)
        ]
        tau_res = evaluate_candidate_promotion(
            baseline,
            tau_cand,
            token_weights={
                "alpha_uncached_input": 1.0,
                "alpha_cached_input": 0.1,
                "alpha_output": 3.0,
            },
            rate_card=None,
        )
        assert tau_res.promoted is True
        assert tau_res.cost_metric_used == "weighted_tokens"
        assert tau_res.classification == PromotionClassification.PROMOTED_EFFICIENCY
        assert tau_res.baseline_metrics.price_weighted_cost is None

    def test_cross_model_transfer_rejects_conflicting_manifest_commit_and_zero_baseline(self):
        flash_base = [
            _make_trial("t-1", model="deepseek-v4-flash", status=TrialStatus.FAILED, score=0.0)
        ]
        flash_cand = [
            _make_trial("t-1", model="deepseek-v4-flash", status=TrialStatus.PASSED, score=1.0)
        ]
        strong_base = [
            _make_trial(
                "t-1", provider="openai", model="gpt-5.4", status=TrialStatus.PASSED, score=1.0
            )
        ]
        strong_cand = [
            _make_trial(
                "t-1", provider="openai", model="gpt-5.4", status=TrialStatus.PASSED, score=1.0
            )
        ]

        zero_base_res = evaluate_cross_model_transfer(
            flash_baseline=flash_base,
            flash_candidate=flash_cand,
            strong_baseline=strong_base,
            strong_candidate=strong_cand,
        )
        assert zero_base_res.comparability_valid is False
        assert zero_base_res.tag == CrossModelTransferTag.INSUFFICIENT_COMPARABILITY
        assert zero_base_res.interaction_ratio_ik is None

        # Conflicting candidate_commit across manifests is rejected.
        valid_fb = [
            _make_trial("t-1", model="deepseek-v4-flash", status=TrialStatus.PASSED, score=1.0)
        ]
        mismatch_manifest_res = evaluate_cross_model_transfer(
            flash_baseline=valid_fb,
            flash_candidate=flash_cand,
            strong_baseline=strong_base,
            strong_candidate=strong_cand,
            flash_manifest={"candidate_commit": "aaa111"},
            strong_manifest={"candidate_commit": "bbb222"},
        )
        assert mismatch_manifest_res.comparability_valid is False
        assert (
            "mismatched_harness_change_candidate_commit"
            in mismatch_manifest_res.comparability_reasons
        )

    def test_preflight_detects_duplicate_tool_schemas_and_initial_task_message_mutation(self):
        dup_schemas = [
            {
                "type": "function",
                "function": {
                    "name": "bash",
                    "description": "run",
                    "parameters": {"type": "object"},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "bash",
                    "description": "dup",
                    "parameters": {"type": "object"},
                },
            },
        ]
        dup_res = audit_worker_request_preflight(tool_schemas=dup_schemas, system_prompt="sys")
        assert dup_res.passed is False
        assert dup_res.schemas_valid is False
        assert "duplicate_tool_schema_name:bash" in dup_res.reasons

        clean_schema = [dup_schemas[0]]
        task_mutated_turns = [
            {
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "Task prompt v1"},
                ],
                "tools": clean_schema,
            },
            {
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "Task prompt mutated on turn 2"},
                ],
                "tools": clean_schema,
            },
        ]
        task_mut_res = audit_worker_request_preflight(turn_requests=task_mutated_turns)
        assert task_mut_res.passed is False
        assert task_mut_res.prefix_byte_stable is False
        assert "unstable_initial_task_prefix_bytes_at_turn_1" in task_mut_res.reasons


# ============================================================================
# 4. PR #174 Verifier Regression Suite (Items 1 through 7)
# ============================================================================


class TestPR174VerificationRegressions:
    def test_p1_strict_token_usage_observation_allowlist_blocks_legacy_inclusive_double_counting(
        self,
    ):
        # 1a) Missing token_usage_observation with input/cache must fail closed as legacy.
        no_obs_trial = TrialResult(
            trial_id="t1__no_obs",
            task_id="t1",
            task_domain=TaskDomain.SOFTWARE_ENGINEERING,
            task_difficulty=TaskDifficulty.EASY,
            status=TrialStatus.PASSED,
            score=1.0,
            verified=True,
            token_usage={"input": 2000, "cache": 1500, "output": 300},
            metadata={},
        )
        excl, raw_obs, reason = extract_trial_exclusive_usage(no_obs_trial)
        assert excl is None
        assert reason == "legacy_or_mixed_schema"
        assert raw_obs == {"input": 2000, "cache": 1500, "output": 300}

        metrics_no_obs = compute_ratio_of_totals_efficiency(
            [no_obs_trial],
            token_weights=(1.0, 0.1, 4.0),
            rate_card=(2.0, 0.2, 8.0),
        )
        assert metrics_no_obs.cache_breakdown_complete is False
        assert metrics_no_obs.weighted_token_cost is None
        assert metrics_no_obs.price_weighted_cost is None
        assert metrics_no_obs.raw_observed_tokens == {
            "input": 2000,
            "cache": 1500,
            "output": 300,
        }

        # 1b) Empty schema or non-complete status must fail closed, even with uncached_input.
        for bad_obs, expected_reason in [
            ({"schema": "", "status": "complete"}, "legacy_or_mixed_schema"),
            ({"schema": USAGE_SCHEMA, "status": "unknown"}, "missing_cache_breakdown"),
            ({"schema": "legacy", "status": "complete"}, "legacy_or_mixed_schema"),
            ({"schema": USAGE_SCHEMA, "status": "incomplete"}, "missing_cache_breakdown"),
        ]:
            bad_trial = {
                "task_id": "t1",
                "status": "passed",
                "score": 1.0,
                "verified": True,
                "token_usage": {
                    "uncached_input": 500,
                    "cached_input": 1500,
                    "output": 300,
                },
                "metadata": {"token_usage_observation": bad_obs},
            }
            ex, _, rsn = extract_trial_exclusive_usage(bad_trial)
            assert ex is None
            assert rsn == expected_reason

    def test_p1_unverified_passed_and_non_passed_statuses_contribute_zero_verified_value(
        self,
    ):
        # TrialResult.verified defaults to False; unverified PASSED must contribute 0.0.
        unverified_passed = TrialResult(
            trial_id="t-unver-pass",
            task_id="t-1",
            task_domain=TaskDomain.SOFTWARE_ENGINEERING,
            task_difficulty=TaskDifficulty.MEDIUM,
            status=TrialStatus.PASSED,
            score=1.0,
            token_usage={"input": 100, "cache": 200, "output": 50},
            metadata={
                "token_usage_observation": {
                    "schema": USAGE_SCHEMA,
                    "status": "complete",
                }
            },
        )
        assert unverified_passed.verified is False
        assert trial_verified_value(unverified_passed) == 0.0

        completed_dict = {
            "task_id": "t-2",
            "status": "completed",
            "score": 1.0,
            "verified": False,
            "token_usage": {"input": 100, "cache": 200, "output": 50},
            "metadata": {
                "token_usage_observation": {
                    "schema": USAGE_SCHEMA,
                    "status": "complete",
                }
            },
        }
        completed_verified_dict = {**completed_dict, "task_id": "t-3", "verified": True}
        assert trial_verified_value(completed_dict) == 0.0
        assert trial_verified_value(completed_verified_dict) == 0.0

        suite = compute_ratio_of_totals_efficiency(
            [unverified_passed, completed_dict, completed_verified_dict],
            rate_card=(1.0, 0.1, 2.0),
        )
        assert suite.verified_value_total == 0.0
        assert suite.zero_value_scheduled_runs == 3
        assert suite.exact_exclusive_tokens["total_tokens"] == 1050

        # Candidate with unverified PASSED runs is rejected against verified baseline.
        verified_base = [_make_trial("t-1", status=TrialStatus.PASSED, score=1.0, verified=True)]
        unverified_cand = [
            _make_trial(
                "t-1",
                status=TrialStatus.PASSED,
                score=1.0,
                verified=False,
                uncached_input=50,
                cached_input=50,
                output_tokens=10,
            )
        ]
        decision = evaluate_candidate_promotion(verified_base, unverified_cand, epsilon=0.05)
        assert decision.promoted is False
        assert decision.candidate_quality == 0.0
        assert decision.classification == PromotionClassification.REJECTED_QUALITY_REGRESSION

    def test_p1_canonical_task_identity_prevents_multidataset_collision_and_cross_model_task_drop(
        self,
    ):
        # Multi-dataset trials sharing bare task_id="fix-git" but distinct harbor_task_id paths.
        ds_a_base = _make_trial(
            "fix-git",
            extra_metadata={"harbor_task_id": {"path": "dataset_a/fix-git"}},
        )
        ds_b_base = _make_trial(
            "fix-git",
            extra_metadata={"harbor_task_id": {"path": "dataset_b/fix-git"}},
        )
        ds_a_cand = _make_trial(
            "fix-git",
            uncached_input=400,
            extra_metadata={"harbor_task_id": {"path": "dataset_a/fix-git"}},
        )
        ds_b_cand = _make_trial(
            "fix-git",
            uncached_input=400,
            extra_metadata={"harbor_task_id": {"path": "dataset_b/fix-git"}},
        )

        # 1) Same arm with dataset_a/fix-git and dataset_b/fix-git does NOT collide.
        paired_ok = evaluate_candidate_promotion(
            [ds_a_base, ds_b_base],
            [ds_a_cand, ds_b_cand],
            rate_card=(1.0, 0.1, 3.0),
        )
        assert paired_ok.promoted is True
        assert paired_ok.paired_tasks == 2

        # 2) Baseline dataset_a/fix-git vs candidate dataset_b/fix-git must NOT pair as "fix-git".
        cross_ds = evaluate_candidate_promotion(
            [ds_a_base],
            [ds_b_cand],
            rate_card=(1.0, 0.1, 3.0),
        )
        assert cross_ds.promoted is False
        assert cross_ds.classification == PromotionClassification.INSUFFICIENT_EVIDENCE
        assert "missing_in_candidate:dataset_a/fix-git" in cross_ds.reasons
        assert "missing_in_baseline:dataset_b/fix-git" in cross_ds.reasons

        # 3) Contradictory task_id vs harbor_task_id and bare ambiguous task_id fail closed.
        contradictory = _make_trial(
            "dataset_a/fix-git",
            extra_metadata={"harbor_task_id": {"path": "dataset_b/fix-git"}},
        )
        contra_res = evaluate_candidate_promotion([ds_a_base], [contradictory])
        assert contra_res.promoted is False
        assert any("contradictory_task_identity" in r for r in contra_res.reasons)

        ambiguous_bare = _make_trial("fix-git")
        ambig_res = evaluate_candidate_promotion([ds_a_base, ds_b_base], [ambiguous_bare])
        assert ambig_res.promoted is False
        assert any("ambiguous_task_identity:fix-git" in r for r in ambig_res.reasons)

        # 4) Cross-model transfer rejects when flash_candidate drops a failed/expensive task.
        fb = [
            _make_trial("t-0", model="deepseek-v4-flash", status=TrialStatus.PASSED, score=1.0),
            _make_trial("t-1", model="deepseek-v4-flash", status=TrialStatus.FAILED, score=0.0),
        ]
        # Dropping t-1 would falsely inflate flash_candidate quality from 0.5 to 1.0.
        fc_dropped = [
            _make_trial("t-0", model="deepseek-v4-flash", status=TrialStatus.PASSED, score=1.0),
        ]
        sb = [
            _make_trial(
                "t-0", provider="openai", model="gpt-5.4", status=TrialStatus.PASSED, score=1.0
            ),
            _make_trial(
                "t-1", provider="openai", model="gpt-5.4", status=TrialStatus.PASSED, score=1.0
            ),
        ]
        sc = list(sb)
        dropped_transfer = evaluate_cross_model_transfer(
            flash_baseline=fb,
            flash_candidate=fc_dropped,
            strong_baseline=sb,
            strong_candidate=sc,
        )
        assert dropped_transfer.comparability_valid is False
        assert dropped_transfer.tag == CrossModelTransferTag.INSUFFICIENT_COMPARABILITY
        assert dropped_transfer.gain_flash is None
        assert dropped_transfer.interaction_ratio_ik is None
        assert (
            "flash_within:mismatched_scheduled_task_set" in dropped_transfer.comparability_reasons
        )

    def test_p2_distinct_model_identifier_and_non_inverted_tier_order(self):
        # Same model differing only in max_output_tokens must be rejected.
        scope_4k = model_scope_from_config(
            {
                "provider": "openai_compatible",
                "model": "deepseek-v4-flash",
                "max_output_tokens": 4000,
            }
        )
        scope_8k = model_scope_from_config(
            {
                "provider": "openai_compatible",
                "model": "deepseek-v4-flash",
                "max_output_tokens": 8000,
            }
        )
        same_model = validate_distinct_model_pair(scope_4k, scope_8k)
        assert same_model["valid"] is False
        assert same_model["reason"] == "identical_model_identifier"

        # Inverted tier order (strong passed as flash_scope, flash passed as strong_scope) rejected.
        strong_scope = model_scope_from_config({"provider": "openai", "model": "gpt-5.4"})
        flash_scope = model_scope_from_config(
            {"provider": "openai_compatible", "model": "deepseek-v4-flash"}
        )
        inverted = validate_distinct_model_pair(strong_scope, flash_scope)
        assert inverted["valid"] is False
        assert inverted["reason"] == "inverted_model_tier_order"

        # End-to-end transfer rejects inverted arguments rather than returning 1/I_k.
        strong_trials = [_make_trial("t-1", provider="openai", model="gpt-5.4")]
        flash_trials = [_make_trial("t-1", model="deepseek-v4-flash")]
        inv_eval = evaluate_cross_model_transfer(
            flash_baseline=strong_trials,
            flash_candidate=strong_trials,
            strong_baseline=flash_trials,
            strong_candidate=flash_trials,
        )
        assert inv_eval.comparability_valid is False
        assert inv_eval.tag == CrossModelTransferTag.INSUFFICIENT_COMPARABILITY
        assert "cross_tier:inverted_model_tier_order" in inv_eval.comparability_reasons

    def test_p2_concurrent_four_thread_replay_locks_and_unifies_sidecar_path(
        self,
        tmp_path: Path,
    ):
        trial_dir = tmp_path / "runs" / "concurrent-trial__01"
        trial_dir.mkdir(parents=True)
        result_path = trial_dir / "result.json"
        traj_path = trial_dir / "trajectory.jsonl"
        payload = {
            "trial_id": "concurrent-trial__01",
            "task_id": "fix-git",
            "status": "failed",
            "score": 0.0,
            "verified": True,
            "verifier_output": "AssertionError",
            "trajectory": [{"type": "tool_call", "tool": "bash", "error": "exit 1"}],
            "tool_calls": [{"tool": "bash", "success": False}],
            "error_log": ["AssertionError"],
        }
        result_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        traj_path.write_text(json.dumps(payload["trajectory"][0]) + "\n", encoding="utf-8")
        result_bytes_before = result_path.read_bytes()
        traj_bytes_before = traj_path.read_bytes()

        barrier = threading.Barrier(4)

        def worker(idx: int):
            # Mix trial_dir and trial_dir / "result.json" targets across racing threads.
            target = trial_dir if idx % 2 == 0 else result_path
            barrier.wait(timeout=5.0)
            return replay_archived_trial_directory(
                target,
                analyzer=lambda view: {"thread": idx, "task": view["task_id"]},
                analyzer_name="ConcurrentAnalyzer",
                analyzer_version=f"v1.{idx}",
            )

        with ThreadPoolExecutor(max_workers=4) as pool:
            receipts = list(pool.map(worker, range(4)))

        assert sorted(r.receipt_sequence for r in receipts) == [1, 2, 3, 4]
        assert not (trial_dir / "result.evaluation_receipts.jsonl").exists()
        from_dir = load_archived_evaluation_receipts(trial_dir)
        from_file = load_archived_evaluation_receipts(result_path)
        assert from_dir == from_file
        assert [r["receipt_sequence"] for r in from_dir] == [1, 2, 3, 4]
        assert result_path.read_bytes() == result_bytes_before
        assert traj_path.read_bytes() == traj_bytes_before

    def test_p2_explicit_diagnostic_slice_holdout_contamination_and_slice_size_bounds(self):
        tasks = [f"task-{i:02d}" for i in range(30)]
        held_in, held_out = partition_holdout_tasks(tasks, fraction=0.3, seed=5)
        assert len(held_out) >= 2

        # diagnostic_slice_size == 0 must return empty slice, never full held_in.
        empty_diag, out_zero = select_disjoint_diagnostic_slice(
            tasks,
            holdout_fraction=0.3,
            holdout_seed=5,
            diagnostic_slice_size=0,
        )
        assert empty_diag == []
        assert out_zero == held_out

        # diagnostic_slice_size < 0 must raise ValueError.
        with pytest.raises(ValueError, match="diagnostic_slice_size must be >= 0"):
            select_disjoint_diagnostic_slice(tasks, diagnostic_slice_size=-1)
        with pytest.raises(ValueError, match="diagnostic_slice_size must be >= 0"):
            run_two_speed_validation_funnel(all_task_ids=tasks, diagnostic_slice_size=-2)

        # Explicit diagnostic_slice_tasks containing a holdout-partition task must fail closed
        # even when held_out_tasks lists only a different subset (no direct list intersection).
        leaked_task = held_out[0]
        other_holdout = [held_out[1]]
        assert is_holdout_task(leaked_task, fraction=0.3, seed=5) is True
        assert set([leaked_task]).isdisjoint(set(other_holdout))

        contaminated_res = run_two_speed_validation_funnel(
            diagnostic_slice_tasks=[held_in[0], leaked_task],
            held_out_tasks=other_holdout,
            holdout_fraction=0.3,
            holdout_seed=5,
            diagnostic_runner=lambda ts: [_make_trial(t) for t in ts],
            held_out_runner=lambda ts: [_make_trial(t) for t in ts],
        )
        assert contaminated_res.promoted is False
        assert contaminated_res.stopped_at_stage == "disjointness_check"
        assert contaminated_res.diagnostic_slice_ran is False
        assert contaminated_res.held_out_ran is False
        assert any(
            f"diagnostic_slice_contains_holdout_task:{leaked_task}" in r
            for r in contaminated_res.reasons
        )

    def test_p3_trial_is_infrastructure_failure_supports_mapping_dicts(self):
        infra_model = _make_trial(
            "t-infra",
            status=TrialStatus.ERROR,
            score=0.0,
            verified=False,
            extra_metadata=finalized_infra_metadata(),
        )
        infra_dict = infra_model.model_dump(mode="json")
        assert trial_is_infrastructure_failure(infra_model) is True
        assert trial_is_infrastructure_failure(infra_dict) is True

        verified_dict = {**infra_dict, "verified": True}
        assert trial_is_infrastructure_failure(verified_dict) is False

        passed_dict = _make_trial("t-pass").model_dump(mode="json")
        metrics = compute_ratio_of_totals_efficiency([passed_dict, infra_dict])
        assert metrics.total_runs == 2
        assert metrics.infrastructure_excluded_runs == 1
        assert metrics.scheduled_runs == 1
        assert metrics.suite_quality == pytest.approx(1.0)
