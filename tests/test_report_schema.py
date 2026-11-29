from __future__ import annotations

import pytest

from mbft.errors import IntegrityError
from mbft.report import comparable, validate_report


def _report() -> dict:
    legs = {
        name: {"total": 10, "passed": 5, "failed": 5}
        for name in ("toolcall", "recovery", "notool", "instruct", "coding")
    }
    return {
        "schema_version": 3,
        "run_id": "run",
        "mode": "real",
        "arm": "base",
        "model": {
            "kind": "base",
            "id": "base",
            "lineage": {"base_id": "base", "base_revision": None},
        },
        "protocol_hash": "p",
        "comparability": {
            "system_hash": "s",
            "max_cases": None,
            "sandbox": "docker",
            "allow_unsafe": False,
            "benchmark_model_hash": None,
        },
        "fixtures": {"manifest": {"sha256": "m"}, "verified": True, "files": {}},
        "tools": {"sha256_canonical": "t"},
        "benchmarks": {"config_hash": "b", "enabled": [], "results": {}},
        "environment": {},
        "legs": legs,
    }


def test_report_rejects_inconsistent_counts() -> None:
    report = _report()
    report["legs"]["toolcall"] = {"total": 10, "passed": 20, "failed": 0}
    with pytest.raises(IntegrityError):
        validate_report(report)


def test_report_rejects_bool_counts() -> None:
    report = _report()
    report["legs"]["toolcall"]["total"] = True
    with pytest.raises(IntegrityError):
        validate_report(report)


def test_report_rejects_missing_comparability() -> None:
    report = _report()
    del report["comparability"]
    with pytest.raises(IntegrityError):
        validate_report(report)


def test_comparable_checks_all_keys() -> None:
    left = _report()
    right = _report()
    assert comparable(left, right)
    right["comparability"]["max_cases"] = 5
    assert not comparable(left, right)
