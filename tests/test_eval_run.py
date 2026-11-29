from __future__ import annotations

import pytest

from mbft.errors import ComparisonError
from mbft.eval_run import compare
from mbft.protocol import Protocol


def _leg(passed: int) -> dict:
    return {"total": 10, "passed": passed, "failed": 10 - passed}


def _report(protocol_hash: str, passed: int = 10) -> dict:
    legs = {name: _leg(passed) for name in ("toolcall", "recovery", "notool", "instruct")}
    legs["coding"] = {
        "total": 0,
        "passed": 0,
        "failed": 0,
        "skipped": True,
        "available": False,
        "reason": "no_enabled_benchmarks",
        "benchmarks": {},
    }
    return {
        "schema_version": 3,
        "run_id": "run",
        "mode": "real",
        "arm": "base",
        "model": {
            "kind": "base",
            "id": "base",
            "revision": "abc",
            "lineage": {"base_id": "base", "base_revision": "abc"},
        },
        "protocol_hash": protocol_hash,
        "comparability": {
            "system_hash": "system",
            "max_cases": None,
            "sandbox": "docker",
            "allow_unsafe": False,
            "benchmark_model_hash": None,
        },
        "fixtures": {
            "manifest": {"sha256": "manifest"},
            "files": {"toolcall.jsonl": {"sha256": "one"}},
            "verified": True,
        },
        "tools": {"sha256_canonical": "tools"},
        "benchmarks": {"config_hash": "bench", "enabled": [], "results": {}},
        "environment": {"python": "3.10"},
        "legs": legs,
    }


def test_compare_accepts_same_protocol() -> None:
    p = Protocol().hash()
    result = compare(_report(p, 8), _report(p, 10))
    assert result["comparable"] is True
    assert result["deltas"]["instruct"]["delta"] == 2


def test_compare_rejects_protocol_mismatch() -> None:
    a = _report(Protocol().hash())
    b = _report(Protocol(max_len=128).hash())
    with pytest.raises(ComparisonError):
        compare(a, b)


def test_compare_rejects_smoke() -> None:
    report = _report("p")
    report["mode"] = "smoke"
    report["model"] = {"kind": "smoke", "id": "stub"}
    with pytest.raises(ComparisonError):
        compare(report, report)


def test_compare_rejects_system_mismatch() -> None:
    base = _report("p")
    trained = _report("p")
    trained["comparability"]["system_hash"] = "other"
    with pytest.raises(ComparisonError):
        compare(base, trained)


def test_compare_uses_lineage_not_loaded_path() -> None:
    base = _report("p")
    trained = _report("p")
    trained["model"]["id"] = "runs/cpt/final"
    trained["model"]["lineage"] = {"base_id": "base", "base_revision": "abc"}
    assert compare(base, trained)["comparable"] is True
