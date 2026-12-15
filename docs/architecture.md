# HarnessEvolver Architecture

Complete architecture documentation for the Heuristic Learning framework.

## Overview

HarnessEvolver applies [Heuristic Learning (HL)](https://trinkle23897.github.io/learning-beyond-gradients/) to the harness engineering problem for TerminalBench 2.0 coding agents.

The core innovation: **do not train neural networks. Run this repository's own
TerminalBench Worker loop, then let Codex operate outside the benchmark as the
HL updater that edits the Worker/harness from verified failure evidence.**

## System Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                    HL Optimization Loop                       │
│                                                               │
│  ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐ │
│  │  RUN     │──▶│ COLLECT  │──▶│ ANALYZE  │──▶│  EDIT    │ │
│  │  tasks   │   │ feedback │   │ failures │   │ harness  │ │
│  └──────────┘   └──────────┘   └──────────┘   └─────┬────┘ │
│       ▲                                              │      │
│       │           ┌──────────┐                      │      │
│       └───────────│ VERIFY   │◀─────────────────────┘      │
│                   │ regression│                              │
│                   └──────────┘                              │
└──────────────────────────────────────────────────────────────┘
```

## Component Design

### 1. HL Core (`hl/`)

The engine that drives the optimization loop.

| File | Purpose |
|------|---------|
| `protocol.py` | Abstract base classes: Policy, StateProvider, FeedbackChannel, MemoryStore, UpdateEngine |
| `types.py` | Pydantic data models: TrialResult, TrialSummary, HarnessPatch, etc. |
| `system.py` | HeuristicSystem: central registry wiring all components together |
| `loop.py` | HLLoop: the outer optimization loop (run→collect→analyze→edit→verify→repeat) |
| `memory.py` | FileSystemMemory: JSON-based storage for trials, summaries, regressions, patches |
| `coupling.py` | CouplingTracker: measures edit impact, triggers compression |
| `goals.py` | Persistent campaign goal and budget accounting |
| `compression.py` | Absorb/compress trigger planning while preserving raw evidence |
| `submit.py` | One-shot submit gate with explicit opt-in and duplicate prevention |

`scripts/submit_once.py --json` reports `outcome_unknown`, `intent_persisted`,
and `result_persistence_failed` separately from the Harbor return code. A
non-dry-run upload exits 1 if the outcome is unknown or the result could
not be saved. Check the retained intent and reconcile the remote status
before taking further action. The at-most-once gate still applies.

### 2. Harness (`harness/`)

The components being optimized — each is an independently versioned, editable "Policy."

| Sub-package | Purpose | Key SOTA Pattern |
|------------|---------|-----------------|
| `prompts/` | System, task, recovery prompt templates | Three-tier separation (Factory Droid) |
| `tools/` | Tool definitions and execution | 6 core tools, todo/goal/verify, correction hints |
| `planning/` | Planning strategies | Todo enforcement + progressive thinking (ForgeCode) |
| `context/` | Context management | 5-layer compaction + isolation (Claude Code) |
| `entrypoint/` | Task entry-point discovery | Semantic scanning + env awareness (ForgeCode + Droid) |
| `recovery/` | Error recovery patterns | Known-failure → recovery mapping (learned over time) |
| `verification/` | Post-task verification | Pre-submission checks + self-testing |

### 3. TerminalBench Integration (`bench/`)

| File | Purpose |
|------|---------|
| `harbor.py` | HarborRunner: wraps `harbor run` CLI |
| `harbor_adapter.py` | Harbor custom agent entrypoint for the self-owned Worker |
| `agent.py` | Python HLAgent shell: bridges LiteLLM/Harbor tools into the Rust Worker core and adapts the Rust result to `TrialResult` |
| `tasks.py` | TaskCatalog: local TerminalBench task loader and status tracking |
| `scoring.py` | Scoring: verifier output parsing + component impact |
| `trajectory.py` | TrajectoryReader: ATIF trajectory analysis |

### 3a. Rust Worker Core (`crates/hl-worker-core/`)

| File | Purpose |
|------|---------|
| `src/main.rs` | JSONL-driven Worker core for prompt/task context initialization, bounded entrypoint scan, same-task memory hints, turns, tool-call dispatch, todo/completion gates, recovery hints, context compaction, and trajectory ordering |

### 4. Meta-Agent (`meta/`)

| File | Purpose |
|------|---------|
| `codex_update.py` | Codex-backed UpdateEngine using `codex exec --json` |
| `missions.py` | Mission-style meta debug packets for external-loop feature selection and validation contracts |
| `packager.py` | Failure packet builder with allowed paths, verifier output, regression contracts |
| `reviewer.py` | Deterministic diff review, forbidden-path checks, rollback helpers |
| `agent.py` | Legacy scaffold MetaAgent retained for deterministic analyzer tests |
| `prompts.py` | Specialized Orchestrator prompts (analysis, edit, compression) |
| `analysis.py` | FailureAnalyzer: pattern→component mapping |
| `suggestion.py` | ImprovementSuggester: structured patch generation |
| `editor.py` | HarnessEditor: safe edit with backup, validation, rollback |

### Mission Debug Layer

Factory's Missions architecture is used here only as a meta-pattern: long work
is split into milestones/features, validation is explicit, and the orchestrator
can create follow-up fix features after validators report gaps. In this repo,
that pattern becomes `meta/missions.py` and `scripts/mission_debug.py`.
Campaign runs can also emit it with `scripts/run_campaign.py --mission-debug`
after the campaign summary is written.

The mission debug layer is intentionally deterministic. It reads existing
campaign summaries or failure trials and emits:

- validation contracts that must pass before an edit is accepted;
- bounded feature candidates for the external HL loop to choose from;
- controls such as `adjust_worker_role`, `adjust_run_cap`, and
  `request_more_evidence`;
- blocked actions that preserve benchmark integrity and the self-owned Worker
  boundary.

It does not spawn external workers, edit benchmark tasks, or mark a campaign
complete. Codex can receive the packet as context through `meta/packager.py`,
but Codex still edits this repository's Worker loop/harness only after the
normal diff review and regression gates.

## Data Flow

```
TerminalBench Task
       │
       ▼
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│ Harbor       │────▶│ HL Worker     │────▶│ Harbor      │
│ custom agent │     │ TAOR loop     │     │ verifier    │
└─────────────┘     └──────────────┘     └──────┬──────┘
                                                 │
                    ┌──────────────┐              │
                    │ TrialResult   │◀─────────────┘
                    │ + artifacts   │
                    └──────┬───────┘
                           │
                           ▼
                    ┌──────────────┐     ┌─────────────┐
                    │ Codex packet  │────▶│ codex exec   │
                    │ + contracts   │     │ bounded edit │
                    └──────────────┘     └──────┬──────┘
                                                 │
                    ┌──────────────┐              │
                    │ PatchReviewer │◀─────────────┘
                    │ + regression  │
                    └──────┬───────┘
                           │
                           ▼
                    ┌──────────────┐
                    │ Regression    │
                    │ Check        │
                    └──────────────┘
                           │
                    ┌──────┴──────┐
                    ▼             ▼
                  PASS          FAIL → ROLLBACK
```

## Design Decisions

1. **Rust Worker core with Python boundary adapters**: Harbor and LiteLLM remain Python-facing, but the dynamically updated Worker loop and harness agent policy live in Rust. Python code only bridges model calls, Harbor environment tools, and the existing `TrialResult` contract.
2. **File-system memory**: Explicit JSON, not vector DB. Inspectable, diffable, git-trackable.
3. **Verifier-grounded**: Worker readiness is not a pass; Harbor/verifier reward is the pass signal.
4. **Prompt-driven but gated**: Codex receives structured packets, but deterministic code reviews diff scope and validation.
5. **Serial-first**: One HL improvement slice at a time, with bounded Harbor task concurrency inside a round when configured. Rounds, Codex updates, and regression checks remain serial.
6. **Every edit recorded**: Codex events, final message, diff, review, and regression status land in trials/diffs/.
7. **Compression required**: CouplingTracker and CompressionEngine flag clutter without deleting raw evidence.
8. **Reference learning is translated, not copied**: External harness projects can inform Codex update strategy, but adopted ideas must become this repo's own Worker/harness interfaces, tests, and validation contracts.

## Prediction, Frontier, And Validation Loop

Codex-backed updates are no longer only reviewed as source diffs. Each accepted
update leaves a falsifiable manifest and is compared against later evidence:

- `meta/packager.py` requires final-report `prediction` fields:
  `expected_fixed_task_classes`, `risk_task_classes`, `expected_metric_delta`,
  `confidence`, and `falsification_window`.
- `meta/codex_update.py` writes `change_manifest.json` beside `git.diff`. The
  manifest captures failure evidence, root cause/generalization, targeted fix,
  changed-file component layers, predicted impact, and the host validation
  ladder used to accept the patch.
- `scripts/run_campaign.py` maintains a same-model per-task frontier under
  `trials/summaries/<campaign>_frontier_<model-scope>.json`. The frontier
  tracks best score, best trial, best packet, last score, attempts, pass/fail
  volatility, and packet-linked regressions.
- The next round after an accepted update writes `change_evaluation.json`
  beside the manifest. It records task flips, prediction hits, prediction
  misses, and whether rollback was recommended or applied.
- Historical `change_evaluation` applicability is governed by explicit minimum
  known comparability conditions: actual `worker_config` (normalized via
  `hl.model_scope.normalize_model_config` with non-empty `provider` and
  `model`), `task_split` identity, `evaluator` identity, and
  `tool_env_interface`. Resolution follows `packet -> evaluation ->
  summary/trial` provenance without ever backfilling from the current run;
  missing, partial, conflicting, or non-unique associations remain `unknown`
  (empty equality never proves compatibility). `updater_provenance` and
  `harness_change_identity` (`base_commit -> candidate_commit`) are tracked
  separately and never by themselves render results non-comparable. Only
  `applicable` evaluations generate mandatory `miss_classes`, `risk_classes`,
  evaluation-sourced `rejected_update_buffer` `required_mutation` constraints,
  homologous `component_lesson`/`post_update_rollback` constraints, or
  evaluation-derived `runner_pivot_policy` `discouraged`/`layer_pressure`
  enforcement; `cross_environment` and `unknown` evaluations remain retained in
  full history as conditional context only.
- Host validation is dynamic. Packet-required commands still run, and the
  updater derives additional checks from changed files: Python compile checks,
  changed-test pytest, campaign dry-runs for meta/script edits, Harbor dry-run
  smoke for Worker/runtime edits, and regression dry-runs when the regression
  gate itself changes. Campaign-scoped Codex updates additionally inject the
  active same-model solved-task regression command, preserving the current
  memory path, model/role, lane, and jobs directory before a patch is accepted.

Worker context compaction uses the serialized UTF-8 JSON size of messages and
tool schemas as a byte estimate, including tool arguments and retained reasoning;
it does not claim an exact token count. The existing compaction threshold remains
configurable. Normal compaction keeps recent complete interaction units. A
new complete tool round keeps every existing bounded head/tail projection until
a provider request accepts it, even when it exceeds the recent-result pruning
window. Transient retries retain this protection; delivered older rounds still
use the original window. The advisory threshold preserves the original short
and recent-history guards and partial-progress behavior; it never drops the
undelivered round, even when the request remains above target. Only a structured
provider context-overflow rejection permits omission: recovery removes older
units first, then may omit the entire pending call/result group with a
`worker_tool_delivery` model notice and a `tool_result_delivery_incomplete`
trajectory event (call IDs, `context_overflow` reason, and byte estimates).
Irreducible system/task/work-state input uses `context_input_unfit`.
This does not raise the context target or replay tools. A
structured provider context-overflow response forces reduction even in short
histories: system/task instructions survive, assistant calls and their parallel
tool results are removed together, and meaningful todo/verification state is
retained. Omitted history is archived in trajectory events, without claiming a
semantic summary. Recovery retries only after a strictly smaller estimated
request; irreducible input returns `context_input_unfit` for external model/input
reconfiguration. This diagnoses a rejected input, not a turn/time/token budget.
Transient provider errors retain their existing recovery path.

The `HarnessConfig.tool_result_archive_enabled` experiment defaults to `false`.
With it off, Worker prompts, schemas, projections, and trajectories retain the
existing contract, including first-delivery protection. Enable it explicitly in
the harness YAML (`version: 0.1.0`, `tool_result_archive_enabled: true`); the
Harbor adapter passes its existing attempt `logs_dir` as the evidence root.
Direct `HLAgent` callers supply `tool_result_evidence_path` or trusted task-context
`evidence_path`. Without a root, captures remain unknown; no fallback host memory
store is created.

When enabled, the Python boundary stores the exact captured ToolResult JSON
(success, output, error, duration, metadata) before Rust projection/normalization
under `<evidence root>/tool-results/<scope>/`. Rust local argument/policy
rejections use the same capture boundary without dispatching an environment
action. Archive reads/index responses are not recursively archived. Each run
creates a fresh opaque scope; trusted host recovery may reopen that same scope.
No model argument can select a scope, directory, host path, or another attempt.
Refs identify journalled captures, never filenames. Checksums, regular-file
checks and no-follow opens reject missing, altered, or symlinked payloads.
Directory creation/opening rejects symlinks at every ancestor and retains a
stable scope descriptor for file operations; replaced directory chains fail
closed without redirecting captures to another attempt.

Two optional tools follow the existing bounded read-window contract:
`tool_result_index(offset=0, limit=16)` discovers refs with call IDs, tool names,
status and `next_offset` (identifier displays cap at 32 characters with explicit
truncation flags); `tool_result_read(ref, offset=0, limit=1024)` returns a
complete JSON envelope with `content`, `total_chars`, `next_offset`, `truncated`,
`capture_status`, and Unicode-character offsets into captured JSON. Concatenate
content pages before decoding the original ToolResult. Index limits are 1–16;
read limits are 1–1024; offsets are nonnegative integers. Entire successful
bounded envelopes survive first delivery to the provider, even with a smaller
ordinary projection limit. Existing provider-overflow recovery may still omit
a whole round; compaction/pruning notices direct the model to rediscover refs.
These tools read evidence only and prescribe no retrieval order or solving phase;
ordinary file tools still support revisable notes.

Capture exactness and upstream coverage are separate. Every stored payload is
the exact boundary JSON; `capture_status` is default-deny upstream coverage.
Only these exact built-in producer types may report `complete` (registry names
and subclasses do not establish coverage):

| Producer allowlist | Verified output-coverage contract |
| --- | --- |
| `FileReadTool` | Successful full range starting at line 1, known EOF/total, returned/end line counts equal total, no continuation or line/output truncation. Memory bounds alone do not imply omission. |
| `FileWriteTool`, `FileEditTool` | Successful publication receipt with `atomic_replace=true`, `publication_state=published`, and no publication error, cleanup or durability warning. Receipts do not claim to contain the file contents. |
| `TodoReadTool`, `TodoWriteTool` | Successful complete task-local list or update receipt; neither producer bounds its output. Pending todos are task state, not omitted output. |

Any explicit partial, truncation, pagination, omission, failure, timeout or
cancellation signal takes precedence, including failed results/error strings,
GrepTool's `partial_results_available`, `read_error_count`, `search_failed`,
omitted result/diagnostic counts, input-line/decode errors, per-line truncation,
publication warnings, and the shell `output bytes omitted` marker. These mean
`partial`. A read starting after line 1 is also partial even when it reaches EOF.
Bounded output (`output_bounded` or `host_output_bounded`) without reliable
coverage, unknown/null/non-mapping metadata, unverified tools (including shell,
verify, grep, glob, goal and done), custom/registered replacements, and missing
required range/publication metadata mean `unknown`. Real built-in executions
and a signal table exercise these rules through capture, index and reads.
Original metadata is captured exactly before bridge annotation normalization.
Credential checks recursively inspect both keys and values at capture and read,
including quoted credential assignments in output/error strings. Credential-name
checks apply only to string values, so numeric/bool/null metrics are retained;
configured credential values, credential strings and forbidden paths remain
checked. Sensitive captures are withheld entirely, never redacted as exact.
An interrupted tool with no completed output has no fabricated
capture. Archive failure, storage/index quota, invalid/cross-attempt refs,
missing/tampered captures, and absent legacy history remain `unknown`.
Discovery always labels historical coverage unknown. Captures containing known
environment/configured provider credentials, credential-shaped values, host HL
memory paths or hidden verifier paths are withheld (`sensitive_capture`), rather
than redacted and mislabelled exact. The archive does not grant new access to
host evidence; existing task-tool guards still apply.

Storage is capped at **16 MiB of captured JSON plus 1 MiB of discovery journal,
with at most 2048 records per scope**. These are archive storage bounds, not
Worker stop policies. Quota errors preserve execution and report unknown capture
status. Files remain with their attempt evidence until the operator applies the
same retention/cleanup policy to that attempt; this experiment adds no automatic
cleanup. Integrity verification rereads a bounded capture on each page/index
lookup, so archive I/O is an explicit cost, not free retrieval.

No model capability improvement is established by offline contract tests.
A later A/B experiment must freeze paired task/environment families (including
held-out families), effective model/provider/reasoning configuration and all
end-to-end resource conditions. Compare flag off/on; an optional storage-only
audit arm must receive no extra solving allowance. Predeclare pairing, total
resources and stopping conditions externally; account for all requests/tokens,
tool actions, archive I/O, retries and wall time. Preserve errors, cancellations,
censored/unknown and incomplete tasks; report verifier quality and exact/no-replay
contracts before cost/coverage. Invocation provenance alone is not proof of equal
historical execution inputs. Default enablement awaits measured tradeoffs.

Trial reports also preserve efficiency evidence parsed from Harbor artifacts:
token usage, cache tokens, cost when available, turns, API calls, provider
latency, API error counts, and cache-hit ratio. Campaign reports aggregate
these metrics by domain, difficulty, task type, and whole campaign so future
updates can optimize reliability and cost, not only pass/fail.

Campaign final and checkpoint reports retain invocation provenance in
`reproducibility`: `trials_config` is the supplied trials path, while
`models_config_path`, `worker_role`, and `worker_role_source` come directly from
the configuration resolver. `config_scope=report_invocation` applies even when
the report aggregates stored trials; these fields do not identify historical
trial inputs. CLI-only model requests retain `models_config_path=null`.
`models_config_priority` remains a discovery search rule, labelled by
`models_config_priority_scope=discovery_search_order`, rather than a selected
source. Callers without source metadata emit `null` instead of inferring files.

Git fields describe `git_scope=report_generation_checkout`: queries run with
explicit `cwd=git_query_cwd`, the absolute invocation directory, which may be a
subdirectory of the checkout. Commit and status describe the enclosing checkout;
`git_observed_at` records collection start in UTC. `git_dirty` is `false` for a
successful clean query, `true` for dirty, and `null` when unavailable. Each
failed query leaves a bounded reason in `git_errors`, using only an exit code
or exception class; commit and status failures remain independent. No raw
configuration or environment dumps, Git diff, status paths, or error text is
copied into these fields. Existing endpoint redaction remains in effect.
Readers of older reports must treat absent fields as unknown, not clean or a
default configuration. Report generation preserves trial/component snapshots
and patch lineage; these observations are not an execution fingerprint or an
atomic Git snapshot and do not change score, Mission, roadmap, or submit gates.

Worker metrics schema `worker_metrics_v1` preserves optional `TrialResult.turn_count`
and `metadata.turn_count`: the number of Rust model-request attempts, including
failed requests and Worker recovery retries. Bootstrap is turn 0 and does not
increment this counter. This is separate from Harbor's generic `n_turns` and
provider API-call counts: LiteLLM's internal HTTP retries are not measured here.
Missing historical counters remain `null`; explicit zero remains known zero.
Harbor parsing and attempt aggregation retain the Worker counter; an aggregate
with a missing attempt stays unknown. Existing `n_turns` campaign metrics keep
their previous meaning.

`TrialResult.tool_calls` contains logical tool outcomes, including failures,
local argument/policy rejections, internal completion verification, and one
bootstrap scan request outcome when bash is available. It is not a physical
dispatch count. The scan has `phase=bootstrap` and is reported separately from
the model-loop policy history, preserving checkpoint and completion behavior.
It still has one `entrypoint_scan` trajectory event. Valid final results replace
the bridge's live mirror, avoiding duplicate outcomes. Interrupted runs preserve
only observed request attempts and completed outcomes with
`metadata.worker_metrics_observation.status=partial`; an in-flight tool can be
absent. The Rust final payload explicitly declares `worker_metrics_schema=worker_metrics_v1`;
older payloads without that declaration keep legacy tool coverage even when
their turn counter is known. Harbor retains the counter/observation and the
existing trajectory format; it does not reconstruct a missing tool history. Token
usage remains independently optional, and none of these counters changes
score, verified status, or Harbor/verifier evidence requirements.

The bootstrap producer requests bounded `pwd`, `ls`, and `find . -maxdepth 2`
discovery in the current task workspace. It does not request discovery of hidden
verifier paths. Default and Harbor shell tools authorize the entire command
before execution. A denied bootstrap request remains one failed logical outcome
with its policy error; its presence in history does not prove execution.

Harbor coroutine cancellation saves the bridge's observed counter and completed
outcomes immediately in context metadata and a `worker_metrics_snapshot` trajectory
event, marked `partial`. It does not await an in-flight Python model/tool call.
A late result can refine this observation only for the same adapter run UUID and
exact task ID, still as partial; stale callbacks and trajectory sinks cannot
overwrite a subsequent run. Missing or malformed top-level job JSON with one
exact surviving trial enriches only Worker metrics while keeping the inherited
score, status, and verifier decision. Cross-record task identity rules still apply.
Cancellation intent is armed before the executor starts and checked after command
resolution, after process registration, and before processing further bridge events;
an early cancellation cannot resume model/tool dispatch when setup later finishes.

Worker usage schema `worker_usage_v1_exclusive_input` defines `input` as
non-cache-hit input, `cache` as cache-hit input, and `output` as generated
tokens. The Python/LiteLLM boundary subtracts the known cached subset from
inclusive `prompt_tokens`; matching aliases count once. Raw Anthropic-shaped
`input_tokens` plus top-level `cache_read_input_tokens` (without LiteLLM prompt
fields) retain exclusive input semantics and include observed cache-creation
tokens in non-cache-hit input. Missing, invalid, or conflicting
counters stay unknown, and a missing call prevents an exact aggregate counter.
Harbor metadata retains the schema and diagnostics; attempt/campaign reports
label coverage and observed subtotals. Cache ratios require known input and
cache. Campaign means use v1 observations and report their sample count. Legacy
and v1 input counters cannot be combined under one denominator. Existing files
without the schema remain readable and labelled `legacy`; they are not silently
recalculated without original usage evidence. The inclusive LiteLLM contract is
documented in its [prompt caching guide](https://docs.litellm.ai/docs/completion/prompt_caching).

The campaign runner also writes a durable analysis layer:

- `trials/analysis/<campaign>/<summary>/overview.md` summarizes failure buckets,
  top affected components, timeout phases, candidate update classes, and raw
  traceability links.
- `trials/analysis/<campaign>/<summary>/detail/<task>.md` stores task-level
  status, score, verifier/error tails, and artifact pointers.
- `meta/packager.py` includes recent overview tails in `campaign_context` so
  Codex can start from compressed evidence instead of re-deriving every claim
  from raw logs.

Two low-cost runner policies add signal before another edit:

- Partial-pass diagnostics rerun only tasks that already have both pass and fail
  history, using `codex_update.partial_pass_diagnostic_k` as audit/reporting
  metadata rather than a diagnostic-attempt count or loop stop condition. This
  helps distinguish stochastic pass@k tasks from consistent pass@1 policy
  failures without changing official leaderboard attempts.
- Task-selection controls (`--random-count`), legacy cap metadata
  (`--max-tasks`, `tasks.max_tasks_per_trial`, `--run-task-cap`), mission debug
  feature counts, and rate-limit concurrency restore waits are scheduling,
  packet-size, audit, or throughput controls only. Random-count and legacy cap
  metadata do not truncate the campaign task pool or per-round task list. These
  fields do not stop or truncate the master loop, Codex update sub-agent,
  diagnostic/context sub-agents, validation/regression sub-agent,
  mission-debug sub-agent, or Worker loop.
- The no-limit contract applies to every loop owner: master, Codex update
  sub-agent, diagnostic/context sub-agents, validation/regression sub-agent,
  mission-debug sub-agent, and Worker task loop. Legacy or compatibility fields
  such as `iterations`, `max_features`, `max_turns`, timeouts, cooldowns, caps,
  counts, and budgets remain audit, scheduling, packet-size, recovery, or
  single-operation metadata only; they must not terminate or skip any master or
  sub-agent loop.
- `failure_class_attempts` records failure class, component layer, packet id,
  mission-selected candidate id when available, acceptance, and next evaluation
  result. Future Codex packets discourage repeated unsuccessful class/layer or
  mission-candidate attempts, while supported attempts preserve the exact
  mission candidate id for evidence-backed extension.

## Saved Trajectory Comparison

`python scripts/compare_trials.py trial_a trial_b` keeps its summary output;
`--json` emits a structured summary. Add `--trajectory` for a read-only view of
saved attempts (also available as the installed `harness-evolver-compare` entry
point):

```bash
harness-evolver-compare trial_a trial_b --trajectory --json \
  --attempt-a task__attempt-a --attempt-b task__attempt-b
```

The view lists both attempt inventories. Each side can auto-select only a unique
attempt; aggregates require exact saved attempt IDs, never array-position pairing.
Different run-specific attempt IDs are allowed for the same task; unknown IDs or
conflicting task/attempt ownership reject comparison. The reader prefers the
local `trajectory.jsonl`, then `trajectory.json`, then embedded result events.
Invalid files are reported rather than silently falling back. The new strict
`TrajectoryReader.diagnose()` leaves legacy `load()` tolerance unchanged.

Projection `saved_trajectory_v2` retains original event order, one-based event
indices and source references, repeated calls, recovery/compaction archives,
bootstrap, completion verification, and cancellation snapshots. Its report lists
all ignored/normalized paths: top-level attempt annotations,
declared tool-event timing annotations, historical optional tool-event transport
IDs and snapshot run UUIDs are ignored;
declared archived message IDs and `tool_result_delivery_incomplete.tool_call_ids[]`
share one mapping by first occurrence within the selected attempt. List order,
duplicate references and links between archive and delivery events are preserved.
Arbitrary IDs/timestamps inside arguments, output or other payloads stay significant.
Archived messages and metrics snapshots never become new executions. Rust request
attempts, logical tool outcomes (including bootstrap), and unknown provider HTTP
counts remain separate; missing legacy metrics stay unknown.

Results are `identical`, `different`, or `partial`; partial evidence always lists
its gaps and cannot establish equality, even if observed events match. The
coverage contract requires current producer evidence for assistant messages,
compaction, overflow recovery and metrics snapshots. Compaction and snapshots
do not require a turn: their producers do not emit one. Missing historical fields
remain unknown/partial. The compact versioned `EVENT_SCHEMAS` table in
`bench/trajectory.py` types only COMMON identity/attempt fields and the events
interpreted by the projection: `context_compaction`, `context_overflow_recovery`,
`tool_result_delivery_incomplete`, `worker_metrics_snapshot`,
`ephemeral_tool_output_pruned`, `tool_call`, `assistant_message`,
`entrypoint_scan` (bootstrap), `llm_error_recovery_prompt`,
`completion_verification`, and `rust_worker_core_cancelled`.
Supplied malformed declared fields are input errors. All other event types and
all undeclared fields have no type validation and compare verbatim as raw
payload (JSON object key order ignored), except COMMON attempt annotations.
Undeclared IDs and timing fields remain significant: a future unnormalized ID
can conservatively yield `different`, never a false `identical`.
Tests cover declared typed/transport paths and only check that interpreted event
names still exist in the current producers. New producer events or fields require
no schema update and do not fail a producer-drift gate in the HL/Codex loop.
Only native complete snapshots
with known counters and terminal Worker status can support equality.
`first_difference` names the **first observable difference in the selected
projection**, with selected position, original source events, and changed fields;
it does not identify a cause. Metric-only differences are reported separately.
`input_error`, `identity_mismatch`, and `selection_required` exit with code 2;
all valid comparisons, including different/partial, exit with code 0. Invalid
JSON-summary inputs also return `input_error`/2 without echoing their contents.
With fewer than two saved trials, `--latest --json` (with or without
`--trajectory`) returns `selection_required`/2; legacy text output is unchanged.

Default payload displays contain type, redacted byte size and redacted SHA-256
summaries. `--expand` explicitly displays local redacted parameters, outputs and
archives. Equality uses saved values before display redaction, so a secret-only
change still registers without revealing it. Credential-key/URL redaction follows
the config boundary; free-text redaction follows campaign analysis patterns
and masks quoted credential fields in JSON output fragments.
Inputs, memory, scoreboard, scores and compaction history are never written.

## External Harness References

Codex work packets include a `harness_reference_contract` so repeated poor
updates can borrow from current harness-engineering practice without drifting
into benchmark delegation or task-specific overfitting.

| Source | Local reference | What to transfer |
|--------|-----------------|------------------|
| Agentic Harness Engineering | `/tmp/harness-evolver-refs/agentic-harness-engineering` | Component/experience/decision observability, evidence-root-cause-fix-impact manifests, and next-iteration falsification of predicted flips |
| Meta-Harness | `/tmp/harness-evolver-refs/meta-harness` | Same-model baseline/frontier comparison, smoke-to-hard-to-full bring-up ladders, and trial-level cost/token/turn/cache metrics |
| TACO | `/tmp/harness-evolver-refs/TACO` | Observation compression rules, uncovered-output detection, reusable rule pools, reproducible freeze/local-only modes, and structure-preserving trajectory shortening |
| OpenClacky | `/tmp/harness-evolver-refs/openclacky` | Cache-stable prompts/tool schemas, small extensibility surfaces, insert-then-compress, layered context-overflow recovery, and direct repo search/read over stale indexes |
| Claude Code large-codebase practices | Official blog | Lightweight `AGENTS.md`/repo context, progressive-disclosure skills, deterministic hooks/checks, specialized sub-contexts, and periodic guidance pruning |
| Self-Harness article | `https://mp.weixin.qq.com/s/sgP8m1nnW7JhsDT7Ki7nVw` | Weakness mining, bounded harness proposal, proposal validation, and same-model self-improvement loop framing |
| Browser Use bitter lesson | `https://browser-use.com/posts/bitter-lesson-agent-frameworks` | Small loop, broad browser/action surface, explicit done-style completion, and context pruning for bulky transient observations |
| pi coding agent | `https://mariozechner.at/posts/2025-11-30-pi-coding-agent/` | Minimal tool surface, visible provider/context handoff, split tool result observability, and session artifacts that can be post-processed |

Reference use is gated by the same update contract as local fixes: it must tie
to campaign evidence, preserve the self-owned Worker boundary, avoid copying
reference agents, avoid changing benchmark definitions, keep same-model
comparisons, and leave concise plus detailed update memory.

Research focus areas are explicit in each Codex work packet: prefer broad
shell/file action space with restrictions learned from evidence, preserve the
Worker `done` plus verifier completion contract, keep bulky context pruning
observable, and expose provider/context/update handoff decisions in artifacts.

Web references also carry fetch constraints. In particular, `mp.weixin.qq.com`
articles must be fetched with GET plus a WeChat mobile client User-Agent
because generic crawler User-Agents and HEAD-only probes can receive an
environment verification page instead of the article body. Preflight must treat
that verification body as unavailable evidence, not a successful article fetch.

## Running Tests

```bash
# Install
pip install -e ".[dev]"

# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_hl_loop.py -v

# With coverage
pytest tests/ -v --cov=hl --cov=harness --cov=bench --cov=meta
```

### Tool-result archive occurrence binding (#161)

Each actual archived tool result retains its immutable capture descriptor and monotonic call occurrence beside the internal message. The provider transport ID remains solely the protocol pairing ID and may repeat across rounds. Message clone, compaction drain and failed-overflow rollback carry or remove that association with the result. Initial history has no trusted occurrence binding; an unbound result remains unknown. Archive read/index results do not replace older descriptors. Reserved internal association fields are stripped from provider requests, returned messages, omitted-history trajectories and serialized request-size accounting. Default-off ordinary request/trajectory bytes remain unchanged. Python scope/sequence refs, storage quotas, integrity/privacy controls and tool execution policies are unchanged.
