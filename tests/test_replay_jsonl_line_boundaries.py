"""Replay must split physical JSONL records, not Unicode text boundaries."""

import json

from harness.context.trajectory_pack import (
    load_archived_evaluation_receipts,
    replay_archived_trial_directory,
)


_TEXT = "first\u2028second\u2029third\u0085fourth\nfifth"


def _write_result(trial_dir):
    result = trial_dir / "result.json"
    result.write_bytes(b'{"trial_id": "archived", "status": "failed"}\n')
    return result


def test_load_receipt_with_unicode_separators(tmp_path):
    _write_result(tmp_path)
    replay_archived_trial_directory(tmp_path, analyzer=lambda _: {"text": _TEXT})

    assert load_archived_evaluation_receipts(tmp_path)[0]["diagnostics"]["text"] == _TEXT


def test_append_after_receipt_with_unicode_separators(tmp_path):
    result = _write_result(tmp_path)
    original = result.read_bytes()
    verifier = tmp_path / "verifier_output.txt"
    verifier.write_bytes(b"archived verdict\n")
    first = replay_archived_trial_directory(tmp_path, analyzer=lambda _: {"text": _TEXT})
    second = replay_archived_trial_directory(tmp_path, analyzer=lambda _: {"text": "next"})

    assert [first.receipt_sequence, second.receipt_sequence] == [1, 2]
    assert [r["diagnostics"]["text"] for r in load_archived_evaluation_receipts(tmp_path)] == [
        _TEXT,
        "next",
    ]
    assert result.read_bytes() == original
    assert verifier.read_bytes() == b"archived verdict\n"


def test_replay_trajectory_with_unicode_separators_and_crlf(tmp_path):
    _write_result(tmp_path)
    trajectory = tmp_path / "trajectory.jsonl"
    events = [{"text": _TEXT}, {"text": "next"}]
    original = ("\r\n".join(json.dumps(e, ensure_ascii=False) for e in events) + "\r\n").encode()
    trajectory.write_bytes(original)

    receipt = replay_archived_trial_directory(
        tmp_path, analyzer=lambda pack: {"events": pack["trajectory"]}
    )

    assert receipt.diagnostics["events"] == events
    assert trajectory.read_bytes() == original
