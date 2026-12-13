"""Worker usage v1: input excludes cache hits; cache is a known input subset.

Provider prompt/input aliases describe inclusive input at the LiteLLM boundary.
Missing or invalid counters stay unknown, including an unobserved cache count.
"""

from typing import Any

USAGE_SCHEMA = "worker_usage_v1_exclusive_input"


def normalize_worker_usage(usage: Any) -> tuple[dict[str, int], dict[str, Any]]:
    def get(obj, key):
        return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)

    diagnostics = []

    def select(name, values):
        present = [value for value in values if value is not None]
        if not present:
            diagnostics.append(f"missing_{name}")
            return None
        if any(type(value) is not int or value < 0 or value > 2**63 - 1 for value in present):
            diagnostics.append(f"invalid_{name}")
            return None
        if any(value != present[0] for value in present[1:]):
            diagnostics.append(f"conflicting_{name}")
            return None
        return present[0]

    prompt = get(usage, "prompt_tokens")
    details = get(usage, "prompt_tokens_details")
    raw_anthropic = prompt is None and details is None and get(usage, "cache_read_input_tokens") is not None
    inclusive = select("input", [prompt, get(usage, "input_tokens")])
    output = select("output", [get(usage, "completion_tokens"), get(usage, "output_tokens")])
    cache = select("cache", [
        get(details, "cached_tokens"),
        get(usage, "cache_read_input_tokens"),
    ])
    counts = {}
    if output is not None:
        counts["output"] = output
    if cache is not None and inclusive is not None:
        if raw_anthropic:
            creation = get(usage, "cache_creation_input_tokens")
            creation = 0 if creation is None else select("cache_creation", [creation])
            if creation is not None and inclusive + creation <= 2**63 - 1:
                counts.update(input=inclusive + creation, cache=cache)
            elif creation is not None:
                diagnostics.append("invalid_input_total")
        elif cache > inclusive:
            diagnostics.append("cache_exceeds_input")
        else:
            counts.update(input=inclusive - cache, cache=cache)
    unknown = sorted({"input", "cache", "output"} - counts.keys())
    invalid = any(not reason.startswith("missing_") for reason in diagnostics)
    return counts, {
        "schema": USAGE_SCHEMA,
        "status": "invalid" if invalid else "incomplete" if unknown else "complete",
        "unknown_fields": unknown,
        "diagnostics": diagnostics,
        "source_input_semantics": "raw_anthropic_exclusive" if raw_anthropic else "litellm_inclusive",
    }


def usage_coverage(trials) -> dict[str, Any]:
    """Label observed aggregate subtotals; never reconstruct legacy counters."""
    trials = list(trials)
    schemas = {
        (trial.metadata.get("token_usage_observation") or {}).get("schema", "legacy")
        if isinstance(trial.metadata.get("token_usage_observation"), dict)
        else "legacy"
        for trial in trials
    }
    observed_subtotals: dict[str, int] = {}
    for key in ("input", "cache", "output"):
        values = [
            trial.token_usage[key]
            for trial in trials
            if isinstance(trial.token_usage.get(key), int)
            and not isinstance(trial.token_usage.get(key), bool)
            and trial.token_usage[key] >= 0
        ]
        if values:
            observed_subtotals[key] = sum(values)
    return {
        "schema": next(iter(schemas)) if len(schemas) == 1 else "mixed_or_empty",
        "trials": len(trials),
        "known_trials": {key: sum(key in trial.token_usage for trial in trials)
                         for key in ("input", "cache", "output")},
        "observed_subtotals": observed_subtotals,
        "totals_are_observed_subtotals": True,
    }


def aggregate_usage_observation(trials) -> dict[str, Any]:
    """Propagate upstream usage observation status across attempts without upgrading."""
    trials = list(trials)
    coverage = usage_coverage(trials)
    schema = coverage["schema"]
    observed_subtotals = dict(coverage.get("observed_subtotals") or {})
    if not trials:
        return {
            "schema": "mixed_or_empty",
            "status": "unknown",
            "unknown_fields": ["cache", "input", "output"],
            "diagnostics": ["no_attempts"],
            "observed_subtotals": {},
        }

    diagnostics: set[str] = set()
    unknown_fields: set[str] = set()
    attempt_statuses: list[str] = []
    for trial in trials:
        raw_obs = trial.metadata.get("token_usage_observation")
        obs = raw_obs if isinstance(raw_obs, dict) else {}
        status = str(obs.get("status") or "unknown")
        attempt_statuses.append(status)
        for item in obs.get("diagnostics") or []:
            if str(item).strip():
                diagnostics.add(str(item).strip())
        raw_unknown = obs.get("unknown_fields")
        if isinstance(raw_unknown, list):
            for field in raw_unknown:
                if str(field).strip():
                    unknown_fields.add(str(field).strip())
        for key in ("input", "cache", "output"):
            val = trial.token_usage.get(key)
            if not (isinstance(val, int) and not isinstance(val, bool) and val >= 0):
                unknown_fields.add(key)
                diagnostics.add(f"missing_{key}")

    if schema != USAGE_SCHEMA:
        return {
            "schema": schema,
            "status": "legacy_or_mixed",
            "unknown_fields": sorted(unknown_fields),
            "diagnostics": sorted(diagnostics),
            "observed_subtotals": observed_subtotals,
        }

    if any(status == "invalid" for status in attempt_statuses):
        agg_status = "invalid"
        if not unknown_fields:
            unknown_fields.update({"input", "cache", "output"})
        diagnostics.add("attempt_usage_invalid")
    elif any(status == "incomplete" for status in attempt_statuses) or unknown_fields:
        agg_status = "incomplete"
        if not unknown_fields:
            unknown_fields.update({"input", "cache", "output"})
            diagnostics.add("attempt_usage_incomplete")
    elif any(status != "complete" for status in attempt_statuses):
        agg_status = "unknown"
        if not unknown_fields:
            unknown_fields.update({"input", "cache", "output"})
        diagnostics.add("attempt_usage_status_unknown")
    else:
        agg_status = "complete"

    return {
        "schema": USAGE_SCHEMA,
        "status": agg_status,
        "unknown_fields": sorted(unknown_fields),
        "diagnostics": sorted(diagnostics),
        "observed_subtotals": observed_subtotals,
    }


def exact_aggregate_usage_totals(
    trials,
    totals: dict[str, int],
    observation: dict[str, Any] | None = None,
) -> dict[str, int]:
    """Return exact aggregate totals, dropping fields marked unknown upstream."""
    compatible = compatible_usage_totals(trials, totals)
    obs = observation if isinstance(observation, dict) else aggregate_usage_observation(trials)
    if obs.get("schema") != USAGE_SCHEMA:
        return compatible
    unknown = set(obs.get("unknown_fields") or [])
    if not unknown:
        return compatible
    return {key: value for key, value in compatible.items() if key not in unknown}


def compatible_usage_totals(trials, totals):
    """Mixed legacy/v1 input has no reconstructible common denominator."""
    if usage_coverage(trials)["schema"] == "mixed_or_empty":
        return {key: value for key, value in totals.items() if key == "output"}
    return totals
