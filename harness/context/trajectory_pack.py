"""Trajectory selection and read-only archived analyzer replay.

Legacy ``max_*`` fields are retained as audit references only. They must not
truncate context for master, diagnostic/context sub-agent, Codex update
sub-agent, validation/regression, mission-debug, or Worker loops.

Archived trajectory replay runs upgraded local diagnostic/attribution analyzers
against deep-copied read-only views and appends versioned evaluation receipts
without ever mutating or overwriting historical Harbor ground-truth verdicts.
"""

from __future__ import annotations

import copy
import fcntl
import hashlib
import json
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

RECEIPT_SCHEMA_VERSION = 1
DEFAULT_RECEIPTS_FILENAME = "evaluation_receipts.jsonl"
_SIDECAR_LOCKS: dict[str, threading.Lock] = {}
_SIDECAR_LOCKS_GUARD = threading.Lock()


def _get_sidecar_lock(sidecar_path: Path) -> threading.Lock:
    key = str(sidecar_path.resolve())
    with _SIDECAR_LOCKS_GUARD:
        lock = _SIDECAR_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _SIDECAR_LOCKS[key] = lock
        return lock

HARBOR_GROUND_TRUTH_FIELDS = (
    "trial_id",
    "task_id",
    "status",
    "score",
    "verified",
    "verifier_output",
    "harbor_job_dir",
    "harbor_trial_dir",
)


def _canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    ).encode("utf-8")


def _normalize_verdict_field(raw: Any) -> Any:
    return getattr(raw, "value", raw)


def extract_harbor_verdict_snapshot(pack: Mapping[str, Any]) -> dict[str, Any]:
    """Extract a canonical snapshot of historical Harbor ground-truth fields."""
    snapshot: dict[str, Any] = {}
    for field_name in HARBOR_GROUND_TRUTH_FIELDS:
        if field_name in pack:
            snapshot[field_name] = copy.deepcopy(_normalize_verdict_field(pack[field_name]))
    return snapshot


def compute_archived_verdict_sha256(pack: Mapping[str, Any]) -> str:
    """Compute SHA-256 over historical Harbor verdict fields and archived trajectory."""
    protected = {
        "verdict": extract_harbor_verdict_snapshot(pack),
        "trajectory": copy.deepcopy(list(pack.get("trajectory") or [])),
        "tool_calls": copy.deepcopy(list(pack.get("tool_calls") or [])),
        "error_log": copy.deepcopy(list(pack.get("error_log") or [])),
    }
    return hashlib.sha256(_canonical_json_bytes(protected)).hexdigest()


@dataclass(frozen=True)
class ReplayEvaluationReceipt:
    """Versioned read-only analyzer evaluation receipt appended to an archived trajectory."""

    schema_version: int
    receipt_id: str
    receipt_sequence: int
    analyzer_name: str
    analyzer_version: str
    replayed_at: str
    source_verdict_sha256: str
    harbor_verdict_snapshot: dict[str, Any]
    diagnostics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "receipt_id": self.receipt_id,
            "receipt_sequence": self.receipt_sequence,
            "analyzer_name": self.analyzer_name,
            "analyzer_version": self.analyzer_version,
            "replayed_at": self.replayed_at,
            "source_verdict_sha256": self.source_verdict_sha256,
            "harbor_verdict_snapshot": copy.deepcopy(self.harbor_verdict_snapshot),
            "ground_truth_mutated": False,
            "ground_truth_authoritative": False,
            "diagnostics": copy.deepcopy(self.diagnostics),
        }


def _pack_dict_from_source(pack: Any) -> dict[str, Any]:
    if hasattr(pack, "model_dump") and callable(pack.model_dump):
        dumped = pack.model_dump(mode="json")
        if isinstance(dumped, dict):
            return copy.deepcopy(dumped)
    if isinstance(pack, Mapping):
        return copy.deepcopy(dict(pack))
    raise TypeError("Archived trajectory pack must be a mapping or TrialResult model")


def _run_readonly_analyzer(
    readonly_pack: dict[str, Any],
    *,
    analyzer: Callable[[dict[str, Any]], Any] | None,
    analyzer_name: str,
) -> tuple[str, dict[str, Any]]:
    isolated_copy = copy.deepcopy(readonly_pack)
    if analyzer is None:
        from hl.attribution import FailureAttributor
        from hl.types import TaskDifficulty, TaskDomain, TrialResult, TrialStatus

        resolved_name = analyzer_name.strip() or "FailureAttributor"
        raw_domain = str(isolated_copy.get("task_domain") or TaskDomain.SOFTWARE_ENGINEERING.value)
        raw_diff = str(isolated_copy.get("task_difficulty") or TaskDifficulty.MEDIUM.value)
        raw_status = str(isolated_copy.get("status") or TrialStatus.FAILED.value)
        domain = (
            TaskDomain(raw_domain)
            if raw_domain in {item.value for item in TaskDomain}
            else TaskDomain.SOFTWARE_ENGINEERING
        )
        difficulty = (
            TaskDifficulty(raw_diff)
            if raw_diff in {item.value for item in TaskDifficulty}
            else TaskDifficulty.MEDIUM
        )
        status = (
            TrialStatus(raw_status)
            if raw_status in {item.value for item in TrialStatus}
            else TrialStatus.ERROR
        )
        trial_view = TrialResult(
            trial_id=str(isolated_copy.get("trial_id") or "archived_trial"),
            task_id=str(isolated_copy.get("task_id") or "archived_task"),
            task_domain=domain,
            task_difficulty=difficulty,
            status=status,
            score=float(isolated_copy.get("score") or 0.0),
            verified=bool(isolated_copy.get("verified", False)),
            verifier_output=str(isolated_copy.get("verifier_output") or ""),
            trajectory=list(isolated_copy.get("trajectory") or []),
            tool_calls=list(isolated_copy.get("tool_calls") or []),
            error_log=[str(item) for item in list(isolated_copy.get("error_log") or [])],
            harbor_stdout=str(isolated_copy.get("harbor_stdout") or ""),
            harbor_stderr=str(isolated_copy.get("harbor_stderr") or ""),
            metadata=dict(isolated_copy.get("metadata") or {}),
        )
        attributor = FailureAttributor()
        attr = attributor.analyze(trial_view)
        return resolved_name, {
            "failure_category": attr.failure_category,
            "affected_components": list(attr.affected_components),
            "component_confidence": dict(attr.component_confidence),
            "evidence": list(attr.evidence),
        }

    resolved_name = (
        analyzer_name.strip()
        or str(getattr(analyzer, "__name__", "") or type(analyzer).__name__)
    )
    raw_output = analyzer(isolated_copy)
    if hasattr(raw_output, "failure_category") and hasattr(raw_output, "affected_components"):
        diagnostics = {
            "failure_category": str(getattr(raw_output, "failure_category", "")),
            "affected_components": list(getattr(raw_output, "affected_components", [])),
            "component_confidence": dict(getattr(raw_output, "component_confidence", {})),
            "evidence": list(getattr(raw_output, "evidence", [])),
        }
    elif isinstance(raw_output, Mapping):
        diagnostics = copy.deepcopy(dict(raw_output))
    else:
        diagnostics = {"result": str(raw_output)}
    return resolved_name, diagnostics


def _build_receipt(
    *,
    analyzer_name: str,
    analyzer_version: str,
    sequence: int,
    source_sha256: str,
    verdict_snapshot: dict[str, Any],
    diagnostics: dict[str, Any],
) -> ReplayEvaluationReceipt:
    clean_version = str(analyzer_version or "").strip()
    if not clean_version:
        raise ValueError("analyzer_version must be a non-empty version string")
    replayed_at = datetime.now(UTC).isoformat()
    id_material = f"{analyzer_name}:{clean_version}:{sequence}:{source_sha256}"
    full_hash = hashlib.sha256(id_material.encode("utf-8")).hexdigest()
    short_hash = "".join(ch for idx, ch in enumerate(full_hash) if idx < 16)
    receipt_id = f"receipt_{sequence:04d}_{short_hash}"
    return ReplayEvaluationReceipt(
        schema_version=RECEIPT_SCHEMA_VERSION,
        receipt_id=receipt_id,
        receipt_sequence=sequence,
        analyzer_name=analyzer_name,
        analyzer_version=clean_version,
        replayed_at=replayed_at,
        source_verdict_sha256=source_sha256,
        harbor_verdict_snapshot=verdict_snapshot,
        diagnostics=diagnostics,
    )


def replay_archived_trajectory_pack(
    pack: Any,
    *,
    analyzer: Callable[[dict[str, Any]], Any] | None = None,
    analyzer_version: str = "v1",
    analyzer_name: str = "",
) -> tuple[dict[str, Any], ReplayEvaluationReceipt]:
    """Replay a local diagnostic/attribution analyzer read-only over an archived pack.

    Returns ``(updated_pack_copy, receipt)`` with the new versioned receipt appended
    under ``evaluation_receipts`` while leaving the input object and all historical
    Harbor ground-truth fields unchanged.
    """
    frozen_pack = _pack_dict_from_source(pack)
    pre_sha256 = compute_archived_verdict_sha256(frozen_pack)
    verdict_snapshot = extract_harbor_verdict_snapshot(frozen_pack)

    resolved_name, diagnostics = _run_readonly_analyzer(
        frozen_pack,
        analyzer=analyzer,
        analyzer_name=analyzer_name,
    )
    existing_raw = frozen_pack.get("evaluation_receipts")
    existing_receipts = (
        [copy.deepcopy(item) for item in existing_raw if isinstance(item, Mapping)]
        if isinstance(existing_raw, list)
        else []
    )
    max_prior = max(
        (int(item.get("receipt_sequence") or 0) for item in existing_receipts),
        default=0,
    )
    next_sequence = max(len(existing_receipts), max_prior) + 1
    receipt = _build_receipt(
        analyzer_name=resolved_name,
        analyzer_version=analyzer_version,
        sequence=next_sequence,
        source_sha256=pre_sha256,
        verdict_snapshot=verdict_snapshot,
        diagnostics=diagnostics,
    )
    existing_receipts.append(receipt.to_dict())
    frozen_pack["evaluation_receipts"] = existing_receipts

    post_sha256 = compute_archived_verdict_sha256(frozen_pack)
    if post_sha256 != pre_sha256:
        raise RuntimeError("Archived Harbor verdict digest changed during read-only replay")
    return frozen_pack, receipt


def _receipts_path_for_archive(
    archive_path: str | Path,
    *,
    receipts_filename: str = DEFAULT_RECEIPTS_FILENAME,
) -> tuple[Path, Path]:
    target = Path(archive_path)
    if target.is_dir():
        result_file = target / "result.json"
        if not result_file.is_file():
            raise FileNotFoundError(f"Archived trial result.json not found in {target}")
        return result_file, target / receipts_filename
    if target.is_file():
        if target.name == "result.json":
            return target, target.parent / receipts_filename
        sidecar = target.with_name(f"{target.stem}.{receipts_filename}")
        return target, sidecar
    raise FileNotFoundError(f"Archived trajectory target does not exist: {target}")


def _iter_jsonl_lines(text: str) -> list[str]:
    """Split JSONL text strictly on physical ASCII line breaks (LF / CRLF).

    Python's ``str.splitlines()`` also splits on Unicode line/paragraph
    separators (U+2028 / U+2029) and other control characters, which are valid
    unescaped characters inside JSON string literals when written with
    ``ensure_ascii=False``.
    """
    lines: list[str] = []
    for raw in text.split("\n"):
        cleaned = raw.rstrip("\r").strip()
        if cleaned:
            lines.append(cleaned)
    return lines


def load_archived_evaluation_receipts(
    archive_path: str | Path,
    *,
    receipts_filename: str = DEFAULT_RECEIPTS_FILENAME,
) -> list[dict[str, Any]]:
    """Load all appended versioned evaluation receipts for an archived trial directory or file."""
    _, sidecar = _receipts_path_for_archive(archive_path, receipts_filename=receipts_filename)
    if not sidecar.is_file():
        return []
    receipts: list[dict[str, Any]] = []
    for stripped in _iter_jsonl_lines(sidecar.read_text(encoding="utf-8")):
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            receipts.append(parsed)
    return receipts


def replay_archived_trial_directory(
    archive_path: str | Path,
    *,
    analyzer: Callable[[dict[str, Any]], Any] | None = None,
    analyzer_version: str = "v1",
    analyzer_name: str = "",
    receipts_filename: str = DEFAULT_RECEIPTS_FILENAME,
) -> ReplayEvaluationReceipt:
    """Read-only replay over an on-disk archived trial directory or pack file.

    Appends a versioned receipt line to ``evaluation_receipts.jsonl`` without
    opening ``result.json``, ``trajectory.jsonl``, or ``verifier_output.txt``
    for writing.
    """
    result_file, sidecar = _receipts_path_for_archive(
        archive_path,
        receipts_filename=receipts_filename,
    )
    original_result_bytes = result_file.read_bytes()
    pack_data = json.loads(original_result_bytes.decode("utf-8"))
    if not isinstance(pack_data, dict):
        raise ValueError(f"Archived trial JSON must decode to an object: {result_file}")

    traj_jsonl = result_file.parent / "trajectory.jsonl"
    original_traj_bytes = traj_jsonl.read_bytes() if traj_jsonl.is_file() else None
    if not pack_data.get("trajectory") and original_traj_bytes is not None:
        events: list[dict[str, Any]] = []
        for stripped in _iter_jsonl_lines(original_traj_bytes.decode("utf-8")):
            decoded = json.loads(stripped)
            if isinstance(decoded, dict):
                events.append(decoded)
        pack_data["trajectory"] = events

    thread_lock = _get_sidecar_lock(sidecar)
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    with thread_lock, sidecar.open("a+", encoding="utf-8", newline="\n") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            handle.seek(0)
            existing_receipts: list[dict[str, Any]] = []
            for stripped_line in _iter_jsonl_lines(handle.read()):
                parsed_line = json.loads(stripped_line)
                if isinstance(parsed_line, dict):
                    existing_receipts.append(parsed_line)
            working_pack = copy.deepcopy(pack_data)
            working_pack["evaluation_receipts"] = existing_receipts
            _, receipt = replay_archived_trajectory_pack(
                working_pack,
                analyzer=analyzer,
                analyzer_version=analyzer_version,
                analyzer_name=analyzer_name,
            )
            handle.seek(0, 2)
            serialized = json.dumps(receipt.to_dict(), sort_keys=True, ensure_ascii=False)
            handle.write(serialized + "\n")
            handle.flush()
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    if result_file.read_bytes() != original_result_bytes:
        raise RuntimeError("Archived result.json bytes were modified during read-only replay")
    if original_traj_bytes is not None and traj_jsonl.read_bytes() != original_traj_bytes:
        raise RuntimeError("Archived trajectory.jsonl bytes were modified during read-only replay")
    return receipt


@dataclass
class TrajectoryPack:
    max_events: int = 80
    max_output_chars: int = 4000

    def select(self, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        _ = self.max_events, self.max_output_chars
        return [dict(event) for event in events]

    def audit_metadata(self, events: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "trajectory_event_count": len(events),
            "max_events_audit_only": self.max_events,
            "max_output_chars_audit_only": self.max_output_chars,
            "max_events_stop_condition": False,
            "max_output_chars_stop_condition": False,
            "trajectory_event_count_stop_condition": False,
            "trajectory_output_chars_stop_condition": False,
            "trajectory_event_count_truncation_stop_condition": False,
            "trajectory_output_char_truncation_stop_condition": False,
            "context_sub_agent_stop_condition": False,
            "codex_update_sub_agent_stop_condition": False,
            "worker_loop_stop_condition": False,
            "loop_stop_condition": False,
            "time_round_token_limit_driven": False,
        }

    def replay_analyzer(
        self,
        archived_source: Any,
        *,
        analyzer: Callable[[dict[str, Any]], Any] | None = None,
        analyzer_version: str = "v1",
        analyzer_name: str = "",
    ) -> tuple[dict[str, Any], ReplayEvaluationReceipt] | ReplayEvaluationReceipt:
        """Replay an upgraded analyzer read-only on an archived pack or trial directory."""
        if isinstance(archived_source, (str, Path)):
            return replay_archived_trial_directory(
                archived_source,
                analyzer=analyzer,
                analyzer_version=analyzer_version,
                analyzer_name=analyzer_name,
            )
        return replay_archived_trajectory_pack(
            archived_source,
            analyzer=analyzer,
            analyzer_version=analyzer_version,
            analyzer_name=analyzer_name,
        )
