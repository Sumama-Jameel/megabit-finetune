from __future__ import annotations

import pytest

from mbft import eval_coding
from mbft.eval_run import compare

CONFIG = {
    "adapters": {
        "coding_accuracy": {"command": "python3 -m evalplus.evaluate --json"},
        "coding_agent": {"command": "python3 -m lcb.evaluate --json"},
    }
}


def _fake(command: str) -> dict:
    if "evalplus" in command:
        return {"available": True, "total": 20, "passed": 15}
    return {"available": False, "error": "not installed"}


def test_run_all_normalizes() -> None:
    result = eval_coding.run_all(CONFIG, runner=_fake)
    assert result["total"] == 20
    assert result["passed"] == 15
    assert result["failed"] == 5
    by_name = {a["name"]: a for a in result["adapters"]}
    assert by_name["coding_accuracy"]["available"] is True
    assert by_name["coding_agent"]["available"] is False
    assert by_name["coding_agent"]["reason"] == "not installed"


def test_config_hash_stable_and_sensitive() -> None:
    a = eval_coding.config_hash(CONFIG)
    assert a == eval_coding.config_hash(CONFIG)
    changed = {"adapters": {"x": {"command": "echo"}}}
    assert a != eval_coding.config_hash(changed)


def test_compare_rejects_benchmark_mismatch() -> None:
    base = {"protocol_hash": "p", "benchmarks_hash": "a", "legs": {}}
    trained = {"protocol_hash": "p", "benchmarks_hash": "b", "legs": {}}
    with pytest.raises(ValueError):
        compare(base, trained)
