from __future__ import annotations

import pytest

from mbft.cli import _load_tools
from mbft.config import load_eval_config
from mbft.errors import ConfigError, MBFTError


def test_bad_tools_json_is_typed_error(tmp_path) -> None:
    path = tmp_path / "tools.json"
    path.write_text("{bad", encoding="utf-8")
    with pytest.raises(MBFTError):
        _load_tools(path)


def test_tools_root_must_be_list(tmp_path) -> None:
    path = tmp_path / "tools.json"
    path.write_text('{"tools": []}', encoding="utf-8")
    with pytest.raises(MBFTError):
        _load_tools(path)


def test_docker_sandbox_requires_config_version_three() -> None:
    with pytest.raises(ConfigError):
        load_eval_config(None, {"schema_version": 2})
