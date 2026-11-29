from __future__ import annotations

import pytest

from mbft.benchmarks.base import _safe_environment, docker_command, run_command
from mbft.config import load_eval_config
from mbft.errors import ConfigError


def test_isolated_vm_is_rejected() -> None:
    with pytest.raises(ConfigError):
        load_eval_config(None, {"sandbox": "isolated-vm"})


def test_docker_command_is_hardened() -> None:
    command, name = docker_command(
        "repo@sha256:" + "a" * 64,
        ["python", "tool"],
        mounts=[("/model", "/model", "ro")],
        workdir="/workspace",
    )
    text = " ".join(command)
    assert name in command
    assert "--read-only" in text
    assert "--cap-drop ALL" in text
    assert "--security-opt no-new-privileges" in text
    assert "--pids-limit" in text
    assert "--memory" in text
    assert "--cpus" in text
    assert "--network none" in text
    assert "--user 10001:10001" in text


def test_safe_environment_drops_secrets(monkeypatch) -> None:
    monkeypatch.setenv("MBFT_TEST_SECRET", "secret")
    monkeypatch.setenv("PATH", "/bin")
    env = _safe_environment({"EXTRA": "value"})
    assert "PATH" in env
    assert "MBFT_TEST_SECRET" not in env
    assert env["EXTRA"] == "value"


def test_run_command_kills_timed_out_process_group(tmp_path) -> None:
    result = run_command(
        ["python3", "-c", "import time; time.sleep(5)"],
        cwd=tmp_path,
        timeout=1,
        log_path=tmp_path / "timeout.log",
    )
    assert result["error"] == "timeout after 1s"
    assert (tmp_path / "timeout.log").is_file()
