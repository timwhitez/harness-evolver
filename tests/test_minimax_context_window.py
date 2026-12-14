"""Unit tests for MiniMax-M4 context window and compaction threshold propagation."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from harbor.cli.utils import parse_kwargs
from pydantic import ValidationError

from bench.agent import HLAgent
from bench.harbor import HarborRunner
from bench.harbor_adapter import HLWorkerHarborAgent
from harness.config import ModelsConfig, RoleModelConfig
from harness.tools.registry import ToolRegistry
from meta.codex_update import CodexUpdateEngine
from scripts.run_trial import resolve_agent_config


def _extract_agent_kwargs(argv: list[str]) -> dict[str, object]:
    raw: list[str] = []
    idx = 0
    while idx < len(argv):
        if argv[idx] == "--agent-kwarg" and idx + 1 < len(argv):
            raw.append(argv[idx + 1])
            idx += 2
        else:
            idx += 1
    return parse_kwargs(raw)


def _extract_codex_config_overrides(command: list[str]) -> list[str]:
    overrides: list[str] = []
    idx = 0
    while idx < len(command):
        if command[idx] == "--config" and idx + 1 < len(command):
            overrides.append(command[idx + 1])
            idx += 2
        else:
            idx += 1
    return overrides


def _trial_args(
    models_config: Path,
    trials_config: Path,
    **overrides: object,
) -> argparse.Namespace:
    values: dict[str, object] = {
        "models_config": str(models_config),
        "trials_config": str(trials_config),
        "env_file": None,
        "worker_role": "worker",
        "agent": "hl-worker",
        "model": None,
        "provider": None,
        "base_url": None,
        "api_key_env": None,
        "reasoning_effort": None,
        "reasoning_max_tokens": None,
        "max_output_tokens": None,
        "model_context_window": None,
        "compaction_char_threshold": None,
        "llm_timeout_seconds": None,
        "tool_timeout_seconds": None,
        "max_retries": None,
        "max_turns_audit": None,
        "n_attempts": None,
        "mounts_json": None,
        "verifier_env": None,
        "yes": False,
        "docker_resource_enabled": True,
        "docker_memory": None,
        "docker_memory_swap": None,
        "docker_cpus": None,
        "docker_pids_limit": None,
        "docker_label": None,
        "docker_log_max_size": None,
        "docker_log_max_file": None,
        "force_build": None,
        "network_hardened_environment": False,
        "network_preflight_mode": None,
        "network_preflight_timeout": None,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


# ---------------------------------------------------------------------------
# 1. RoleModelConfig validation, redaction, and litellm_kwargs non-leakage
# ---------------------------------------------------------------------------


def test_role_model_config_accepts_positive_context_and_compaction_fields(
    tmp_path: Path,
) -> None:
    cfg = RoleModelConfig(
        provider="openai_compatible",
        api="responses",
        base_url="https://api.minimax.io/v1",
        api_key_env="MINIMAX_API_KEY",
        model="MiniMax-M4",
        model_context_window=500_000,
        compaction_char_threshold=1_200_000,
        reasoning={"effort": "max"},
        max_output_tokens=16384,
        timeout_seconds=180,
        max_retries=3,
    )
    assert cfg.model_context_window == 500_000
    assert cfg.compaction_char_threshold == 1_200_000

    default_cfg = RoleModelConfig(model="MiniMax-M4")
    assert default_cfg.model_context_window is None
    assert default_cfg.compaction_char_threshold is None

    yaml_path = tmp_path / "local.yaml"
    yaml_path.write_text(
        """
roles:
  worker:
    provider: openai_compatible
    api: responses
    base_url: "https://api.minimax.io/v1"
    api_key_env: MINIMAX_API_KEY
    model: MiniMax-M4
    model_context_window: 500000
    compaction_char_threshold: 950000
    reasoning:
      effort: max
    max_output_tokens: 16384
    timeout_seconds: 180
    max_retries: 3
""".strip()
        + "\n",
        encoding="utf-8",
    )
    loaded = ModelsConfig.from_yaml(yaml_path)
    role = loaded.get_role("worker")
    assert role.model_context_window == 500_000
    assert role.compaction_char_threshold == 950_000


@pytest.mark.parametrize("field", ["model_context_window", "compaction_char_threshold"])
@pytest.mark.parametrize(
    "bad_value",
    [
        True,
        False,
        0,
        -1,
        -500_000,
        500_000.5,
        500_000.0,
        math.inf,
        math.nan,
        "500000",
        "invalid",
        "",
    ],
)
def test_role_model_config_rejects_invalid_context_and_compaction_values(
    field: str,
    bad_value: object,
) -> None:
    with pytest.raises((ValidationError, ValueError)):
        RoleModelConfig(model="MiniMax-M4", **{field: bad_value})


def test_litellm_kwargs_never_leaks_context_window_or_compaction_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MINIMAX_API_KEY", "test-minimax-fake-token")
    cfg = RoleModelConfig(
        provider="openai_compatible",
        api="responses",
        base_url="https://api.minimax.io/v1",
        api_key_env="MINIMAX_API_KEY",
        model="MiniMax-M4",
        model_context_window=500_000,
        compaction_char_threshold=1_200_000,
        reasoning={"effort": "max"},
        max_output_tokens=16384,
        timeout_seconds=180,
        max_retries=3,
        extra={
            "model_context_window": 500_000,
            "compaction_char_threshold": 1_200_000,
        },
    )

    for with_tools in (False, True):
        kwargs = cfg.litellm_kwargs(with_tools=with_tools)
        assert "model_context_window" not in kwargs
        assert "compaction_char_threshold" not in kwargs
        assert kwargs["model"] == "openai/responses/MiniMax-M4"
        assert kwargs["api_base"] == "https://api.minimax.io/v1"
        assert kwargs["api_key"] == "test-minimax-fake-token"
        assert kwargs["max_tokens"] == 16384
        assert kwargs["timeout"] == 180
        assert kwargs["num_retries"] == 3
        assert kwargs["reasoning_effort"] == {"effort": "max"}
        assert kwargs["allowed_openai_params"] == ["reasoning_effort"]


def test_redacted_model_config_preserves_context_fields_without_secrets() -> None:
    models = ModelsConfig(
        roles={
            "worker": RoleModelConfig(
                provider="openai_compatible",
                api="responses",
                base_url="https://user:pass@api.minimax.io/v1?token=secret-query",
                api_key_env="MINIMAX_API_KEY",
                model="MiniMax-M4",
                model_context_window=500_000,
                compaction_char_threshold=1_200_000,
                reasoning={"effort": "max"},
            )
        }
    )

    redacted_role = models.get_role("worker").redacted()
    redacted_all = models.redacted()
    serialized = json.dumps(redacted_all, sort_keys=True)

    assert redacted_role["model_context_window"] == 500_000
    assert redacted_role["compaction_char_threshold"] == 1_200_000
    assert redacted_role["api_key"] == "<from env>"
    assert redacted_role["base_url_host"] == "api.minimax.io"
    assert "base_url" not in redacted_role
    assert "secret-query" not in serialized
    assert "user:pass" not in serialized


# ---------------------------------------------------------------------------
# 2. Teacher Codex (CodexUpdateEngine) command & environment propagation
# ---------------------------------------------------------------------------


def test_codex_update_engine_emits_model_context_window_and_minimax_provider(
    tmp_path: Path,
) -> None:
    env_file = tmp_path / ".env.local"
    env_file.write_text("MINIMAX_API_KEY=test-minimax-env-value\n", encoding="utf-8")

    engine = CodexUpdateEngine(
        repo_root=tmp_path,
        events_dir=tmp_path / "diffs",
        model="MiniMax-M4",
        sandbox="danger-full-access",
        reasoning_effort="max",
        model_context_window=500_000,
        provider_name="minimax",
        provider_base_url="https://api.minimax.io/v1",
        provider_env_key="MINIMAX_API_KEY",
        provider_wire_api="responses",
        provider_requires_openai_auth=False,
        codex_config_home=".codex/teacher-home",
        env_file=env_file,
    )

    command = engine.build_command(
        packet_path=tmp_path / "packet.json",
        final_message_path=tmp_path / "final.json",
        schema_path=tmp_path / "schema.json",
    )
    overrides = _extract_codex_config_overrides(command)

    assert 'model_reasoning_effort="max"' in overrides
    assert "model_context_window=500000" in overrides
    assert 'model_provider="minimax"' in overrides
    provider_override = (
        'model_providers.minimax={ name = "minimax", '
        'base_url = "https://api.minimax.io/v1", wire_api = "responses", '
        'env_key = "MINIMAX_API_KEY", requires_openai_auth = false }'
    )
    assert provider_override in overrides

    # Every emitted --config override must parse cleanly as TOML.
    parsed = tomllib.loads("\n".join(overrides))
    assert parsed["model_context_window"] == 500_000
    assert parsed["model_reasoning_effort"] == "max"
    assert parsed["model_provider"] == "minimax"
    assert parsed["model_providers"]["minimax"] == {
        "name": "minimax",
        "base_url": "https://api.minimax.io/v1",
        "wire_api": "responses",
        "env_key": "MINIMAX_API_KEY",
        "requires_openai_auth": False,
    }

    env = engine._subprocess_env()
    assert env["MINIMAX_API_KEY"] == "test-minimax-env-value"
    assert env["CODEX_HOME"] == str((tmp_path / ".codex" / "teacher-home").resolve())


def test_codex_update_engine_omits_model_context_window_when_unset(
    tmp_path: Path,
) -> None:
    engine = CodexUpdateEngine(
        repo_root=tmp_path,
        events_dir=tmp_path / "diffs",
        model="MiniMax-M4",
    )
    command = engine.build_command(
        packet_path=tmp_path / "packet.json",
        final_message_path=tmp_path / "final.json",
    )
    overrides = _extract_codex_config_overrides(command)
    assert not any(item.startswith("model_context_window=") for item in overrides)


@pytest.mark.parametrize(
    "bad_value",
    [True, False, 0, -1, -500_000, 500_000.5, 500_000.0, "500000", "abc"],
)
def test_codex_update_engine_rejects_invalid_model_context_window(
    tmp_path: Path,
    bad_value: object,
) -> None:
    with pytest.raises(ValueError, match="model_context_window"):
        CodexUpdateEngine(
            repo_root=tmp_path,
            events_dir=tmp_path / "diffs",
            model_context_window=bad_value,  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# 3. run_trial resolution & validation + Harbor command/metadata plumbing
# ---------------------------------------------------------------------------


def test_resolve_agent_config_propagates_and_prefers_explicit_cli_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models_config = tmp_path / "local.yaml"
    models_config.write_text(
        """
roles:
  worker:
    provider: openai_compatible
    api: responses
    base_url: "https://api.minimax.io/v1"
    api_key_env: MINIMAX_API_KEY
    model: MiniMax-M4
    model_context_window: 500000
    compaction_char_threshold: 900000
    reasoning:
      effort: max
    max_output_tokens: 16384
    timeout_seconds: 180
    max_retries: 3
""".strip()
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    from_role = resolve_agent_config(
        _trial_args(models_config, tmp_path / "missing-trials.yaml"),
        argparse.ArgumentParser(prog="test"),
    )
    assert from_role["model_context_window"] == 500_000
    assert from_role["compaction_char_threshold"] == 900_000

    overridden = resolve_agent_config(
        _trial_args(
            models_config,
            tmp_path / "missing-trials.yaml",
            model_context_window=250_000,
            compaction_char_threshold=700_000,
        ),
        argparse.ArgumentParser(prog="test"),
    )
    assert overridden["model_context_window"] == 250_000
    assert overridden["compaction_char_threshold"] == 700_000


@pytest.mark.parametrize(
    ("overrides", "expected_error"),
    [
        ({"model_context_window": 0}, "model_context_window must be positive"),
        ({"model_context_window": -100}, "model_context_window must be positive"),
        ({"model_context_window": "0"}, "model_context_window must be positive"),
        (
            {"model_context_window": True},
            "model_context_window must be an integer, not a boolean",
        ),
        (
            {"model_context_window": False},
            "model_context_window must be an integer, not a boolean",
        ),
        (
            {"model_context_window": math.inf},
            "model_context_window must be a finite integer",
        ),
        (
            {"model_context_window": math.nan},
            "model_context_window must be a finite integer",
        ),
        ({"model_context_window": "abc"}, "model_context_window must be an integer"),
        (
            {"compaction_char_threshold": 0},
            "compaction_char_threshold must be positive",
        ),
        (
            {"compaction_char_threshold": -1},
            "compaction_char_threshold must be positive",
        ),
        (
            {"compaction_char_threshold": True},
            "compaction_char_threshold must be an integer, not a boolean",
        ),
        (
            {"compaction_char_threshold": False},
            "compaction_char_threshold must be an integer, not a boolean",
        ),
        (
            {"compaction_char_threshold": "bad"},
            "compaction_char_threshold must be an integer",
        ),
    ],
)
def test_resolve_agent_config_rejects_invalid_context_and_compaction_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    overrides: dict[str, object],
    expected_error: str,
) -> None:
    models_config = tmp_path / "models.yaml"
    models_config.write_text(
        """
roles:
  worker:
    provider: openai_compatible
    model: MiniMax-M4
    model_context_window: 500000
    compaction_char_threshold: 1200000
""".strip()
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    with pytest.raises(SystemExit):
        resolve_agent_config(
            _trial_args(models_config, tmp_path / "missing-trials.yaml", **overrides),
            argparse.ArgumentParser(prog="test"),
        )
    assert expected_error in capsys.readouterr().err


def test_run_trial_cli_dry_run_forwards_context_window_and_compaction_flags(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    models_config = tmp_path / "local.yaml"
    models_config.write_text(
        """
roles:
  worker:
    provider: openai_compatible
    api: responses
    base_url: "https://api.minimax.io/v1"
    api_key_env: MINIMAX_API_KEY
    model: MiniMax-M4
    model_context_window: 500000
    reasoning:
      effort: max
    max_output_tokens: 16384
    timeout_seconds: 180
    max_retries: 3
""".strip()
        + "\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "run_trial.py"),
            "--task",
            "demo-task",
            "--models-config",
            str(models_config),
            "--trials-config",
            str(tmp_path / "missing-trials.yaml"),
            "--compaction-char-threshold",
            "850000",
            "--dry-run",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "model_context_window=500000" in proc.stdout
    assert "compaction_char_threshold=850000" in proc.stdout


def test_harbor_runner_metadata_and_kwargs_include_only_configured_context_fields(
    tmp_path: Path,
) -> None:
    runner = HarborRunner(dataset_path=None, jobs_dir=tmp_path)

    cmd_unset = runner.build_command(
        "demo-task",
        {"agent": "hl-worker", "model": "MiniMax-M4", "model_context_window": None},
        job_name="job-unset",
    )
    ak_unset = _extract_agent_kwargs(cmd_unset.argv)
    assert "model_context_window" not in ak_unset
    assert "compaction_char_threshold" not in ak_unset
    meta_unset = runner._model_config_metadata({"model": "MiniMax-M4"})
    assert "model_context_window" not in meta_unset
    assert "compaction_char_threshold" not in meta_unset

    cmd_set = runner.build_command(
        "demo-task",
        {
            "agent": "hl-worker",
            "model": "MiniMax-M4",
            "model_context_window": 500_000,
            "compaction_char_threshold": 1_100_000,
        },
        job_name="job-set",
    )
    ak_set = _extract_agent_kwargs(cmd_set.argv)
    assert ak_set["model_context_window"] == 500_000
    assert ak_set["compaction_char_threshold"] == 1_100_000
    meta_set = runner._model_config_metadata(
        {
            "model": "MiniMax-M4",
            "model_context_window": 500_000,
            "compaction_char_threshold": 1_100_000,
        }
    )
    assert meta_set["model_context_window"] == 500_000
    assert meta_set["compaction_char_threshold"] == 1_100_000


# ---------------------------------------------------------------------------
# 4. HLWorkerHarborAgent precedence, Harbor kwarg parsing, and end-to-end
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model_context_window", "compaction_char_threshold", "expected_threshold"),
    [
        # (c) Neither set -> existing 120_000 default
        (None, None, 120_000),
        ("", "null", 120_000),
        # (b) Scaled from model_context_window with 120_000 floor
        (500_000, None, 1_200_000),
        ("500000", None, 1_200_000),
        (" 500000 ", "", 1_200_000),
        (200_000, None, 480_000),
        (32_000, None, 120_000),
        (10_000, None, 120_000),
        # (a) Explicit compaction_char_threshold always wins
        (500_000, 950_000, 950_000),
        (500_000, " 80000 ", 80_000),
        (None, 750_000, 750_000),
        (None, "60000", 60_000),
    ],
)
def test_harbor_adapter_compaction_threshold_precedence_and_string_parsing(
    tmp_path: Path,
    model_context_window: object,
    compaction_char_threshold: object,
    expected_threshold: int,
) -> None:
    adapter = HLWorkerHarborAgent(
        logs_dir=tmp_path / "logs",
        model_name="MiniMax-M4",
        provider="openai_compatible",
        api="responses",
        base_url="https://api.minimax.io/v1",
        api_key_env="MINIMAX_API_KEY",
        reasoning_effort="max",
        model_context_window=model_context_window,  # type: ignore[arg-type]
        compaction_char_threshold=compaction_char_threshold,  # type: ignore[arg-type]
    )
    worker = adapter._build_agent(ToolRegistry())
    assert worker.compaction_char_threshold == expected_threshold
    rust_request = worker._rust_worker_request("solve task", {"task_id": "t1"})
    assert rust_request["thresholds"]["compaction_char_threshold"] == expected_threshold


@pytest.mark.parametrize("field", ["model_context_window", "compaction_char_threshold"])
@pytest.mark.parametrize(
    "bad_value",
    [
        True,
        False,
        0,
        "0",
        -1,
        "-500000",
        "true",
        "false",
        "abc",
        500_000.5,
        500_000.0,
        "500000.5",
        math.inf,
        math.nan,
        [500_000],
    ],
)
def test_harbor_adapter_rejects_invalid_context_and_compaction_kwargs(
    tmp_path: Path,
    field: str,
    bad_value: object,
) -> None:
    with pytest.raises(ValueError, match=field):
        HLWorkerHarborAgent(
            logs_dir=tmp_path / "logs",
            model_name="MiniMax-M4",
            **{field: bad_value},
        )


@pytest.mark.parametrize(
    "raw_kwarg",
    [
        "model_context_window=true",
        "model_context_window=false",
        "model_context_window=0",
        "model_context_window=-10",
        "model_context_window=500000.5",
        "compaction_char_threshold=true",
        "compaction_char_threshold=0",
        "compaction_char_threshold=-100",
    ],
)
def test_harbor_adapter_rejects_invalid_parsed_harbor_cli_kwargs(
    tmp_path: Path,
    raw_kwarg: str,
) -> None:
    parsed = parse_kwargs([raw_kwarg])
    with pytest.raises(ValueError):
        HLWorkerHarborAgent(
            logs_dir=tmp_path / "logs",
            model_name="MiniMax-M4",
            **parsed,
        )


def test_minimax_m4_end_to_end_config_harbor_adapter_worker_plumbing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MINIMAX_API_KEY", "test-minimax-fake-secret")
    models_yaml = tmp_path / "local.yaml"
    models_yaml.write_text(
        """
roles:
  worker:
    provider: openai_compatible
    api: responses
    base_url: "https://api.minimax.io/v1"
    api_key_env: MINIMAX_API_KEY
    model: MiniMax-M4
    model_context_window: 500000
    reasoning:
      effort: max
    max_output_tokens: 16384
    timeout_seconds: 180
    max_retries: 3
""".strip()
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    # 1. Config -> resolve_agent_config
    agent_config = resolve_agent_config(
        _trial_args(models_yaml, tmp_path / "missing-trials.yaml"),
        argparse.ArgumentParser(prog="test"),
    )
    assert agent_config["provider"] == "openai_compatible"
    assert agent_config["api"] == "responses"
    assert agent_config["reasoning_effort"] == "max"
    assert agent_config["model_context_window"] == 500_000
    assert agent_config["compaction_char_threshold"] is None

    # 2. agent_config -> HarborRunner.build_command -> real Harbor parse_kwargs
    runner = HarborRunner(dataset_path=None, jobs_dir=tmp_path / "jobs")
    cmd = runner.build_command("demo-task", agent_config, job_name="minimax-job")
    ak = _extract_agent_kwargs(cmd.argv)
    assert ak["provider"] == "openai_compatible"
    assert ak["api"] == "responses"
    assert ak["reasoning_effort"] == "max"
    assert ak["model_context_window"] == 500_000
    assert "compaction_char_threshold" not in ak

    # 3. Harbor kwargs -> HLWorkerHarborAgent -> HLAgent
    adapter = HLWorkerHarborAgent(
        logs_dir=tmp_path / "agent_logs",
        model_name=str(agent_config["model"]),
        **ak,
    )
    worker = adapter._build_agent(ToolRegistry())
    assert isinstance(worker, HLAgent)
    assert worker.compaction_char_threshold == 1_200_000
    assert worker.role_config is not None
    assert worker.role_config.model_context_window == 500_000
    assert worker.role_config.compaction_char_threshold is None

    # 4. Rust worker bridge request receives scaled compaction threshold
    rust_request = worker._rust_worker_request("solve task", {"task_id": "demo-task"})
    assert rust_request["thresholds"]["compaction_char_threshold"] == 1_200_000

    # 5. Outbound LiteLLM kwargs keep Responses + effort=max and leak nothing unknown
    completion_kwargs = worker._completion_kwargs_for_bridge(
        messages=[{"role": "user", "content": "hi"}],
        tool_schemas=[
            {
                "type": "function",
                "function": {
                    "name": "bash",
                    "description": "run bash",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
    )
    assert completion_kwargs["model"] == "openai/responses/MiniMax-M4"
    assert completion_kwargs["api_base"] == "https://api.minimax.io/v1"
    assert completion_kwargs["api_key"] == "test-minimax-fake-secret"
    assert completion_kwargs["reasoning_effort"] == {"effort": "max"}
    assert completion_kwargs["allowed_openai_params"] == ["reasoning_effort"]
    assert completion_kwargs["max_tokens"] == 16384
    assert completion_kwargs["timeout"] == 180
    assert completion_kwargs["num_retries"] == 3
    assert "model_context_window" not in completion_kwargs
    assert "compaction_char_threshold" not in completion_kwargs

    # 6. Direct HLAgent default stays unchanged (reactive overflow fallback untouched)
    assert HLAgent().compaction_char_threshold == 120_000
