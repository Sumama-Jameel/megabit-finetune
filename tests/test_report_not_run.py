"""A leg that did not run is not a score of zero."""

from __future__ import annotations

import pytest

from mbft import report
from mbft.errors import IntegrityError


def _leg(**values) -> dict:
    base = {"total": 0, "passed": 0, "failed": 0}
    base.update(values)
    return base


def _report() -> dict:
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
        "legs": {name: _leg() for name in report.LEGS},
    }


def test_report_rejects_zero_cases_without_status() -> None:
    with pytest.raises(IntegrityError):
        report.validate_report(_report())


def test_report_accepts_not_run_with_reason() -> None:
    payload = _report()
    payload["legs"] = {
        name: _leg(status="not_run", reason="adapter not supplied")
        for name in report.LEGS
    }
    report.validate_report(payload)


def test_report_rejects_not_run_with_counts() -> None:
    payload = _report()
    payload["legs"]["toolcall"] = _leg(
        total=2, passed=2, status="not_run", reason="should not happen"
    )
    with pytest.raises(IntegrityError):
        report.validate_report(payload)
