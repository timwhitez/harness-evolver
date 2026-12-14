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


def _valid_usage_int(value: Any) -> int | None:
    if type(value) is int and 0 <= value <= 2**63 - 1:
        return value
    return None


def _select_valid_usage_int(values: list[Any]) -> int | None:
    present = [value for value in values if value is not None]
    if not present:
        return None
    if any(_valid_usage_int(value) is None for value in present):
        return None
    if any(value != present[0] for value in present[1:]):
        return None
    return present[0]


def extract_raw_usage_counts(
    usage: Any,
    counts: dict[str, int] | None = None,
    observation: dict[str, Any] | None = None,
) -> dict[str, int]:
    """Extract known per-turn raw token counts without fabricating missing values.

    Returned fields follow provider/ATIF inclusive-prompt conventions:
    ``prompt_tokens``, ``completion_tokens``, ``cached_tokens``,
    ``reasoning_tokens``, and ``total_tokens``.
    """

    def get(obj: Any, key: str) -> Any:
        if obj is None:
            return None
        return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)

    if counts is None or observation is None:
        counts, observation = normalize_worker_usage(usage)

    diagnostics = set(str(d) for d in (observation.get("diagnostics") or []))
    source_semantics = str(observation.get("source_input_semantics") or "")
    prompt_details = get(usage, "prompt_tokens_details")
    completion_details = get(usage, "completion_tokens_details")

    raw: dict[str, int] = {}

    if "input" in counts and "cache" in counts:
        prompt_sum = counts["input"] + counts["cache"]
        if prompt_sum <= 2**63 - 1:
            raw["prompt_tokens"] = prompt_sum
    elif (
        source_semantics != "raw_anthropic_exclusive"
        and not ({"invalid_input", "conflicting_input", "cache_exceeds_input"} & diagnostics)
    ):
        prompt_val = _select_valid_usage_int(
            [get(usage, "prompt_tokens"), get(usage, "input_tokens")]
        )
        if prompt_val is not None:
            raw["prompt_tokens"] = prompt_val

    if "cache" in counts:
        raw["cached_tokens"] = counts["cache"]
    elif not ({"invalid_cache", "conflicting_cache", "cache_exceeds_input"} & diagnostics):
        cached_val = _select_valid_usage_int(
            [get(prompt_details, "cached_tokens"), get(usage, "cache_read_input_tokens")]
        )
        if cached_val is not None:
            raw["cached_tokens"] = cached_val

    if "output" in counts:
        raw["completion_tokens"] = counts["output"]

    reasoning_val = _select_valid_usage_int(
        [get(completion_details, "reasoning_tokens"), get(usage, "reasoning_tokens")]
    )
    if reasoning_val is not None:
        raw["reasoning_tokens"] = reasoning_val

    total_val = _valid_usage_int(get(usage, "total_tokens"))
    if total_val is not None:
        raw["total_tokens"] = total_val
    elif "prompt_tokens" in raw and "completion_tokens" in raw:
        total_sum = raw["prompt_tokens"] + raw["completion_tokens"]
        if total_sum <= 2**63 - 1:
            raw["total_tokens"] = total_sum

    return raw


def summarize_usage_observations(
    observations: list[dict[str, Any]],
    token_usage: dict[str, int],
) -> dict[str, Any]:
    """Summarize per-call ``token_usage_observation`` events into trial metadata."""
    valid_usage = {
        key: value
        for key, value in token_usage.items()
        if key in {"input", "cache", "output"} and _valid_usage_int(value) is not None
    }
    return {
        "schema": USAGE_SCHEMA if observations and all(
            event.get("schema") == USAGE_SCHEMA for event in observations
        ) else "legacy",
        "status": "invalid" if any(event.get("status") == "invalid" for event in observations)
        else "complete" if set(valid_usage) >= {"input", "cache", "output"}
        else "incomplete",
        "calls": len(observations),
        "unknown_fields": sorted({"input", "cache", "output"} - valid_usage.keys()),
        "diagnostics": sorted({
            str(reason)
            for event in observations
            for reason in (event.get("diagnostics") or [])
            if str(reason)
        }),
    }


def _recover_usage_from_observation_events(
    obs_events: list[dict[str, Any]],
) -> tuple[dict[str, int], dict[str, Any] | None]:
    if not obs_events:
        return {}, None

    all_v1 = all(event.get("schema") == USAGE_SCHEMA for event in obs_events)
    any_invalid = any(event.get("status") == "invalid" for event in obs_events)
    any_incomplete = any(event.get("status") == "incomplete" for event in obs_events)
    any_unknown = any(event.get("status") == "unknown" for event in obs_events)
    diagnostics = sorted({
        str(reason)
        for event in obs_events
        for reason in (event.get("diagnostics") or [])
        if str(reason)
    })

    # Extract per-turn exclusive counts from each event without fabricating unknowns.
    per_turn_counts: list[dict[str, int]] = []
    any_numeric_present = False
    for event in obs_events:
        turn_counts: dict[str, int] = {}
        event_unknown = {
            str(f).strip()
            for f in (event.get("unknown_fields") or [])
            if str(f).strip()
        }
        event_invalid = event.get("status") == "invalid"
        if event_invalid and not (event_unknown & {"input", "cache", "output"}):
            event_unknown.update({"input", "cache", "output"})
        raw_usage = event.get("usage")
        if isinstance(raw_usage, dict):
            for key in ("input", "cache", "output"):
                if key in event_unknown:
                    continue
                val = _valid_usage_int(raw_usage.get(key))
                if val is not None:
                    turn_counts[key] = val
                    any_numeric_present = True
        # Fall back to ATIF/raw fields on the event when exclusive `usage` dict
        # wasn't recorded explicitly (only when not marked invalid/unknown).
        if "output" not in turn_counts and "output" not in event_unknown and not event_invalid:
            out_val = _valid_usage_int(event.get("completion_tokens"))
            if out_val is not None:
                turn_counts["output"] = out_val
                any_numeric_present = True
        if (
            all_v1
            and not event_invalid
            and "input" not in turn_counts
            and "cache" not in turn_counts
            and not ({"input", "cache"} & event_unknown)
        ):
            prompt_val = _valid_usage_int(event.get("prompt_tokens"))
            cached_val = _valid_usage_int(event.get("cached_tokens"))
            if prompt_val is not None and cached_val is not None and cached_val <= prompt_val:
                turn_counts["input"] = prompt_val - cached_val
                turn_counts["cache"] = cached_val
                any_numeric_present = True
        per_turn_counts.append(turn_counts)

    if not any_numeric_present:
        # Check whether the last event carried authoritative cumulative_usage
        # (only if all prior events had no unknown/invalid taint for those keys).
        last_cum = obs_events[-1].get("cumulative_usage")
        if isinstance(last_cum, dict):
            all_unknown = {
                str(f).strip()
                for event in obs_events
                for f in (event.get("unknown_fields") or [])
                if str(f).strip()
            }
            if any(
                event.get("status") == "invalid"
                and not (
                    {
                        str(f).strip()
                        for f in (event.get("unknown_fields") or [])
                        if str(f).strip()
                    }
                    & {"input", "cache", "output"}
                )
                for event in obs_events
            ):
                all_unknown.update({"input", "cache", "output"})
            recovered_cum: dict[str, int] = {}
            for key in ("input", "cache", "output"):
                if key in all_unknown:
                    continue
                val = _valid_usage_int(last_cum.get(key))
                if val is not None:
                    recovered_cum[key] = val
            if recovered_cum:
                obs = summarize_usage_observations(obs_events, recovered_cum)
                if any_invalid:
                    obs["status"] = "invalid"
                elif any_incomplete:
                    obs["status"] = "incomplete"
                elif any_unknown:
                    obs["status"] = "unknown"
                elif not all_v1 and obs["status"] == "complete":
                    obs["status"] = "unknown"
                if diagnostics:
                    obs["diagnostics"] = diagnostics
                obs["recovered_from"] = "trajectory.jsonl"
                return recovered_cum, obs
        if any_invalid or any_incomplete or any_unknown:
            obs = summarize_usage_observations(obs_events, {})
            if any_invalid:
                obs["status"] = "invalid"
            elif any_incomplete:
                obs["status"] = "incomplete"
            else:
                obs["status"] = "unknown"
            if diagnostics:
                obs["diagnostics"] = diagnostics
            obs["recovered_from"] = "trajectory.jsonl"
            return {}, obs
        return {}, None

    recovered: dict[str, int] = {}
    for key in ("input", "cache", "output"):
        if all(key in turn_counts for turn_counts in per_turn_counts):
            total = sum(turn_counts[key] for turn_counts in per_turn_counts)
            if total <= 2**63 - 1:
                recovered[key] = total

    obs = summarize_usage_observations(obs_events, recovered)
    if any_invalid:
        obs["status"] = "invalid"
    elif any_incomplete:
        obs["status"] = "incomplete"
    elif any_unknown and obs["status"] == "complete":
        obs["status"] = "unknown"
    elif not all_v1 and obs["status"] == "complete":
        obs["status"] = "unknown"
    if diagnostics:
        obs["diagnostics"] = diagnostics
    obs["recovered_from"] = "trajectory.jsonl"
    return recovered, obs


def _recover_usage_from_atif(
    atif_doc: dict[str, Any],
) -> tuple[dict[str, int], dict[str, Any] | None]:
    if not isinstance(atif_doc, dict):
        return {}, None

    final_metrics = atif_doc.get("final_metrics")
    if isinstance(final_metrics, dict):
        extra = final_metrics.get("extra") if isinstance(final_metrics.get("extra"), dict) else {}
        schema = str(extra.get("token_usage_schema") or "").strip()
        status = str(extra.get("token_usage_status") or "").strip()
        raw_unknown = extra.get("unknown_fields")
        unknown_fields = {
            str(f).strip()
            for f in (raw_unknown if isinstance(raw_unknown, list) else [])
            if str(f).strip()
        }
        raw_diagnostics = extra.get("diagnostics")
        diagnostics = sorted({
            str(d).strip()
            for d in (raw_diagnostics if isinstance(raw_diagnostics, list) else [])
            if str(d).strip()
        })
        prompt_val = _valid_usage_int(final_metrics.get("total_prompt_tokens"))
        cached_val = _valid_usage_int(final_metrics.get("total_cached_tokens"))
        completion_val = _valid_usage_int(final_metrics.get("total_completion_tokens"))
        uncached_val = _valid_usage_int(extra.get("uncached_input_tokens"))
        calls_val = _valid_usage_int(extra.get("calls"))

        if schema == USAGE_SCHEMA:
            recovered: dict[str, int] = {}
            if "output" not in unknown_fields and completion_val is not None:
                recovered["output"] = completion_val
            if "cache" not in unknown_fields and cached_val is not None:
                recovered["cache"] = cached_val
            if "input" not in unknown_fields:
                if uncached_val is not None:
                    recovered["input"] = uncached_val
                elif (
                    status == "complete"
                    and prompt_val is not None
                    and cached_val is not None
                    and cached_val <= prompt_val
                ):
                    recovered["input"] = prompt_val - cached_val
            final_unknown = sorted(
                unknown_fields | ({"input", "cache", "output"} - recovered.keys())
            )
            if status == "invalid":
                obs_status = "invalid"
            elif status == "complete" and not final_unknown:
                obs_status = "complete"
            elif status in {"incomplete", "complete"}:
                obs_status = "incomplete"
            else:
                obs_status = "unknown"
            obs: dict[str, Any] = {
                "schema": USAGE_SCHEMA,
                "status": obs_status,
                "unknown_fields": final_unknown,
                "diagnostics": diagnostics,
                "recovered_from": "trajectory.json",
            }
            if calls_val is not None:
                obs["calls"] = calls_val
            return recovered, obs

        if schema or status:
            # Explicit non-v1 Worker provenance (e.g. schema="legacy" emitted for
            # legacy_bridge_inclusive_input runs): fail closed inside final_metrics
            # so empty/invalid totals never fall through to per-step metrics,
            # respect unknown_fields, and preserve status, diagnostics, and calls.
            recovered_legacy: dict[str, int] = {}
            if "output" not in unknown_fields and completion_val is not None:
                recovered_legacy["output"] = completion_val
            cache_exceeds_prompt = (
                "input" not in unknown_fields
                and "cache" not in unknown_fields
                and prompt_val is not None
                and cached_val is not None
                and cached_val > prompt_val
            )
            if (
                "cache" not in unknown_fields
                and cached_val is not None
                and not cache_exceeds_prompt
            ):
                recovered_legacy["cache"] = cached_val
            if (
                "input" not in unknown_fields
                and prompt_val is not None
                and not cache_exceeds_prompt
            ):
                if "cache" not in unknown_fields and cached_val is not None:
                    recovered_legacy["input"] = prompt_val - cached_val
                else:
                    recovered_legacy["input"] = prompt_val
            final_unknown = sorted(
                unknown_fields | ({"input", "cache", "output"} - recovered_legacy.keys())
            )
            if status == "invalid":
                obs_status = "invalid"
            elif status == "complete" and not final_unknown:
                obs_status = "complete"
            elif status in {"incomplete", "complete"}:
                obs_status = "incomplete"
            else:
                obs_status = "unknown"
            legacy_obs: dict[str, Any] = {
                "schema": "legacy",
                "status": obs_status,
                "unknown_fields": final_unknown,
                "diagnostics": diagnostics,
                "recovered_from": "trajectory.json",
            }
            if calls_val is not None:
                legacy_obs["calls"] = calls_val
            return recovered_legacy, legacy_obs

        # Generic ATIF final_metrics without explicit Worker provenance:
        # keep schema="legacy" so we never upgrade into the strict v1 allowlist,
        # while still preserving known totals without fabricating unknowns.
        generic: dict[str, int] = {}
        if completion_val is not None:
            generic["output"] = completion_val
        if cached_val is not None:
            generic["cache"] = cached_val
        if prompt_val is not None:
            if cached_val is not None and cached_val <= prompt_val:
                generic["input"] = prompt_val - cached_val
            else:
                generic["input"] = prompt_val
        if generic:
            return generic, {
                "schema": "legacy",
                "status": "unknown",
                "unknown_fields": sorted({"input", "cache", "output"} - generic.keys()),
                "diagnostics": [],
                "recovered_from": "trajectory.json",
            }

    # Fallback: sum ATIF per-step agent metrics if final_metrics is absent.
    steps = atif_doc.get("steps")
    if isinstance(steps, list):
        step_metrics = [
            step.get("metrics")
            for step in steps
            if isinstance(step, dict)
            and step.get("source") == "agent"
            and isinstance(step.get("metrics"), dict)
        ]
        if step_metrics:
            summed: dict[str, int] = {}
            comp_vals = [_valid_usage_int(m.get("completion_tokens")) for m in step_metrics]
            if all(v is not None for v in comp_vals):
                summed["output"] = sum(v for v in comp_vals if v is not None)
            prompt_vals = [_valid_usage_int(m.get("prompt_tokens")) for m in step_metrics]
            cache_vals = [_valid_usage_int(m.get("cached_tokens")) for m in step_metrics]
            if all(v is not None for v in cache_vals):
                summed["cache"] = sum(v for v in cache_vals if v is not None)
            if all(v is not None for v in prompt_vals):
                prompt_sum = sum(v for v in prompt_vals if v is not None)
                if "cache" in summed and summed["cache"] <= prompt_sum:
                    summed["input"] = prompt_sum - summed["cache"]
                else:
                    summed["input"] = prompt_sum
            if summed:
                return summed, {
                    "schema": "legacy",
                    "status": "unknown",
                    "unknown_fields": sorted({"input", "cache", "output"} - summed.keys()),
                    "diagnostics": [],
                    "recovered_from": "trajectory.json",
                }
    return {}, None


def recover_usage_from_trajectory(
    trajectory: list[dict[str, Any]],
    atif_doc: dict[str, Any] | None = None,
) -> tuple[dict[str, int], dict[str, Any] | None]:
    """Recover exact token_usage and observation from trajectory artifacts.

    Prefers native ``trajectory.jsonl`` ``token_usage_observation`` events (which
    carry per-turn and cumulative ``worker_usage_v1_exclusive_input`` counts) and
    falls back to ATIF ``trajectory.json`` ``final_metrics`` / step ``metrics``.
    Never fabricates unknown counts or upgrades incomplete/invalid observations.
    """
    obs_events = [
        event
        for event in (trajectory or [])
        if isinstance(event, dict) and event.get("type") == "token_usage_observation"
    ]
    if obs_events:
        recovered, obs = _recover_usage_from_observation_events(obs_events)
        if recovered or obs is not None:
            return recovered, obs

    # Support trajectory list containing an embedded ATIF document (from TrajectoryReader.load on .json).
    candidate_atif = atif_doc
    if candidate_atif is None and trajectory:
        for item in trajectory:
            if isinstance(item, dict) and "schema_version" in item and isinstance(item.get("steps"), list):
                candidate_atif = item
                break
    if isinstance(candidate_atif, dict):
        return _recover_usage_from_atif(candidate_atif)
    return {}, None
