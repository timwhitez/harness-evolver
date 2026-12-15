"""Verifier-scope regression tests for contract-mechanism attribution."""

from __future__ import annotations

from hl.failure_mechanisms import (
    VM_SERVICE_READINESS_CONTRACT,
    _has_vm_service_readiness_failure,
    _trial_text,
    _trial_verifier_text,
    failure_mechanisms_for_trial,
)
from hl.types import TaskDifficulty, TaskDomain, TrialResult, TrialStatus


def _vm_contract_trial(**overrides) -> TrialResult:
    fields = dict(
        trial_id="generic-vm-trial",
        task_id="generic-vm-task",
        task_domain=TaskDomain.SYSTEM_ADMINISTRATION,
        task_difficulty=TaskDifficulty.HARD,
        status=TrialStatus.TIMEOUT,
        score=0.0,
        verified=True,
        verifier_output='{"reward": 0.0}',
        metadata={},
    )
    fields.update(overrides)
    return TrialResult(**fields)


def test_vm_service_readiness_mechanism_ignores_worker_authored_text():
    verifier_logs = (
        "## ctrf.json\n"
        '{"results": {"tests": ['
        '{"name": "test_outputs.py::test_qemu_running_with_correct_params", '
        '"status": "passed"}, '
        '{"name": "test_outputs.py::test_windows_keys_with_visual_feedback", '
        '"status": "failed", "trace": "AssertionError: Windows keyboard test '
        'failed: No key caused >=10% image difference"}]}}'
    )
    trial = _vm_contract_trial(
        metadata={"verifier_logs": verifier_logs},
        error_log=["Agent execution timed out after 3600.0 seconds", verifier_logs],
        trajectory=[
            {
                "type": "tool_call",
                "tool": "bash",
                "args": {"command": "# HMP monitor: telnet 127.0.0.1:4444"},
                "output": (
                    "ls: cannot access '/root/hl-verifier-cache': "
                    "No such file or directory"
                ),
                "success": True,
            }
        ],
    )

    # The combined text still contains the VM-looking markers from the Worker.
    assert _has_vm_service_readiness_failure(_trial_text(trial)) is True
    # But a verifier contract mechanism must not be manufactured by Worker text.
    assert VM_SERVICE_READINESS_CONTRACT not in [
        mechanism.name for mechanism in failure_mechanisms_for_trial(trial)
    ]
    assert "telnet 127.0.0.1:4444" not in _trial_verifier_text(trial)


def test_vm_service_readiness_mechanism_reads_metadata_verifier_logs():
    verifier_logs = (
        "FAILED ../tests/test_outputs.py::test_sshpass\n"
        "def test_sshpass():\n"
        '    subprocess.run(["sshpass", "-p", "password123", "ssh", '
        '"-p", "2222", "root@localhost", "uname -r"], check=True)\n'
        "stderr = 'kex_exchange_identification: read: Connection reset by peer'\n"
        "This test verifies QEMU Alpine Linux, SSH server accessibility, "
        "root login, and kernel version 6.6.4-1-lts."
    )
    trial = _vm_contract_trial(metadata={"verifier_logs": verifier_logs})

    assert VM_SERVICE_READINESS_CONTRACT in [
        mechanism.name for mechanism in failure_mechanisms_for_trial(trial)
    ]


def test_vm_service_readiness_mechanism_reads_verifier_output():
    verifier_output = (
        "FAILED test_outputs.py::test_sshpass\n"
        "subprocess.run(['sshpass', '-p', 'password123', 'ssh', '-p', '2222', "
        "'root@localhost', 'uname -r'], check=True)\n"
        "stderr = 'kex_exchange_identification: Connection reset by peer'\n"
        "QEMU Alpine Linux SSH server accessibility check failed."
    )
    trial = _vm_contract_trial(verifier_output=verifier_output)

    assert VM_SERVICE_READINESS_CONTRACT in [
        mechanism.name for mechanism in failure_mechanisms_for_trial(trial)
    ]
