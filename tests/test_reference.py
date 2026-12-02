from __future__ import annotations

import json
from pathlib import Path

import pytest

from mbft.errors import IntegrityError
from mbft.reference import compare_external, load_reference, validate_external_reference


def _reference() -> dict:
    return {
        "schema_version": 1,
        "kind": "published_official_reference",
        "retrieved": "2026-12-02",
        "model": "Qwen3-0.6B-Base",
        "model_revision_published": False,
        "external_reference_supported": True,
        "strict_mbft_compare_supported": False,
        "source": {
            "name": "Qwen3 Technical Report",
            "table": 8,
            "url": "https://arxiv.org/html/2505.09388",
        },
        "supporting_sources": ["https://huggingface.co/Qwen/Qwen3-0.6B-Base"],
        "metric_definition": {
            "name": "evalplus_four_way_average",
            "unit": "percent",
            "formula": (
                "mean(humaneval_base_pass_at_1, humaneval_plus_pass_at_1, "
                "mbpp_base_pass_at_1, mbpp_plus_pass_at_1) * 100"
            ),
            "datasets": ["humaneval", "mbpp"],
            "decoding": "greedy",
            "prompt": "direct_completion",
            "mini": False,
            "dataset_versions": {"humaneval_plus": "v0.1.10", "mbpp_plus": "v0.2.0"},
        },
        "benchmarks": {
            "EvalPlus": 36.23,
            "MultiPL-E": 24.58,
            "MBPP": 36.6,
            "CRUX-O": 27.0,
        },
    }


def _report(metric: float | None = 40.0) -> dict:
    legs = {
        name: {"total": 10, "passed": 8, "failed": 2}
        for name in ("toolcall", "recovery", "notool", "instruct")
    }
    legs["coding"] = {
        "total": 0,
        "passed": 0,
        "failed": 0,
        "available": True,
        "skipped": False,
        "benchmarks": {
            "evalplus": {
                "available": True,
                "metrics": {"evalplus_average": metric} if metric is not None else {},
                "metric_definition": _reference()["metric_definition"],
            }
        },
    }
    return {
        "schema_version": 3,
        "run_id": "run",
        "mode": "real",
        "arm": "trained",
        "model": {
            "kind": "adapter",
            "id": "Qwen3-0.6B-Base",
            "lineage": {"base_id": "Qwen3-0.6B-Base", "base_revision": "abc"},
        },
        "protocol_hash": "p",
        "comparability": {
            "system_hash": "s",
            "max_cases": None,
            "sandbox": "docker",
            "allow_unsafe": False,
            "benchmark_model_hash": "h",
        },
        "fixtures": {"manifest": {"sha256": "m"}, "verified": True, "files": {}},
        "tools": {"sha256_canonical": "t"},
        "benchmarks": {"config_hash": "b", "enabled": ["evalplus"], "results": {}},
        "environment": {},
        "legs": legs,
    }


def test_load_reference(tmp_path: Path) -> None:
    path = tmp_path / "reference.json"
    path.write_text(json.dumps(_reference()), encoding="utf-8")
    loaded = load_reference(path)
    assert loaded["model"] == "Qwen3-0.6B-Base"


def test_invalid_reference_is_rejected() -> None:
    reference = _reference()
    reference["kind"] = "local_report"
    with pytest.raises(IntegrityError):
        validate_external_reference(reference)


def test_external_reference_compares_matching_metric() -> None:
    result = compare_external(_reference(), _report())
    assert result["comparable"] is True
    assert result["comparison_kind"] == "external_reference"
    assert result["strict"] is False
    assert result["metrics"]["EvalPlus"]["delta"] == pytest.approx(3.77)


def test_external_reference_reports_unknown_revision() -> None:
    result = compare_external(_reference(), _report())
    revision = next(gate for gate in result["gates"] if gate["name"] == "model.revision")
    assert revision["ok"] is True
    assert revision["status"] == "unknown"


def test_external_reference_without_metric_is_not_comparable() -> None:
    result = compare_external(_reference(), _report(metric=None))
    assert result["comparable"] is False
    assert result["metrics"]["EvalPlus"]["report"] is None
