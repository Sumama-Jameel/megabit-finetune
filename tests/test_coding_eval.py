from __future__ import annotations

import pytest

from mbft import eval_coding
from mbft.errors import BenchmarkError, ComparisonError
from mbft.eval_run import compare


def _report(protocol_hash: str) -> dict:
    legs = {
        name: {"total": 1, "passed": 1, "failed": 0}
        for name in ("toolcall", "recovery", "notool", "instruct")
    }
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

CONFIG = {
    "benchmarks": {
        "evalplus": {"enabled": True, "dataset": "humaneval"},
    }
}


def test_config_hash_stable_and_sensitive() -> None:
    a = eval_coding.config_hash(CONFIG)
    assert a == eval_coding.config_hash(CONFIG)
    changed = {"benchmarks": {"evalplus": {"enabled": True, "dataset": "mbpp"}}}
    assert a != eval_coding.config_hash(changed)


def test_run_benchmarks_rejects_unsupported_sandbox(tmp_path) -> None:
    with pytest.raises(BenchmarkError):
        eval_coding.run_benchmarks(
            CONFIG,
            model_path=str(tmp_path),
            out_dir=tmp_path / "out",
            sandbox="isolated-vm",
        )


def test_run_benchmarks_rejects_unknown_name(tmp_path) -> None:
    config = {"benchmarks": {"unknown": {"enabled": True}}}
    with pytest.raises(BenchmarkError):
        eval_coding.run_benchmarks(
            config,
            model_path=str(tmp_path),
            out_dir=tmp_path / "out",
            sandbox="docker",
        )


def test_compare_rejects_benchmark_mismatch() -> None:
    base = _report("p")
    trained = _report("p")
    trained["benchmarks"]["config_hash"] = "other"
    with pytest.raises(ComparisonError):
        compare(base, trained)
