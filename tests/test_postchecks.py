from __future__ import annotations

import pytest

from mbft.checkpoint import (
    forgetting_check,
    run_postchecks,
    select_checkpoint,
    sha256_file,
    verify_checkpoint,
    write_checkpoint_manifest,
)
from mbft.errors import IntegrityError


def _report(passed: int) -> dict:
    legs = {
        name: {"total": 20, "passed": passed, "failed": 20 - passed}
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
        "arm": "test",
        "model": {
            "kind": "base",
            "id": "base",
            "revision": "abc",
            "lineage": {"base_id": "base", "base_revision": "abc"},
        },
        "protocol_hash": "p",
        "benchmarks_hash": "b",
        "comparability": {
            "system_hash": "system",
            "max_cases": None,
            "sandbox": "docker",
            "allow_unsafe": False,
            "benchmark_model_hash": None,
        },
        "fixtures": {
            "manifest": {"sha256": "m"},
            "files": {},
            "verified": True,
        },
        "tools": {"sha256_canonical": "tools"},
        "benchmarks": {"config_hash": "b", "enabled": [], "results": {}},
        "environment": {},
        "legs": legs,
    }


def test_verify_checkpoint(tmp_path) -> None:
    directory = tmp_path / "weights"
    directory.mkdir()
    (directory / "model.safetensors").write_bytes(b"abc")
    digest = sha256_file(directory / "model.safetensors")
    assert verify_checkpoint(directory, {"model.safetensors": digest})["ok"]
    assert not verify_checkpoint(directory, {"model.safetensors": "0" * 64})["ok"]


def test_postchecks_writes_verification(tmp_path) -> None:
    checkpoint = tmp_path / "run" / "final"
    checkpoint.mkdir(parents=True)
    (checkpoint / "model.bin").write_bytes(b"x")
    write_checkpoint_manifest(checkpoint, tmp_path / "run" / "checkpoint_manifest.json")
    config = {
        "model": {"id": "base"},
        "evaluation": {
            "general_legs": ["instruct"],
            "forgetting_tolerance": 1,
            "merge_adapter": False,
            "selection_requires_eval": True,
        },
    }
    record = run_postchecks(
        checkpoint,
        config,
        eval_report=_report(10),
        base_report=_report(11),
        checkpoint_manifest=tmp_path / "run" / "checkpoint_manifest.json",
    )
    assert record["ok"]
    assert record["checkpoint"]["ok"]
    assert record["selection"]["basis"] == "evaluation"
    path = tmp_path / "run" / "verification.json"
    assert path.is_file()


def test_postchecks_requires_external_manifest(tmp_path) -> None:
    checkpoint = tmp_path / "run" / "final"
    checkpoint.mkdir(parents=True)
    (checkpoint / "model.bin").write_bytes(b"x")
    record = run_postchecks(checkpoint, {}, checkpoint_manifest=None)
    assert not record["ok"]
    assert record["checkpoint"]["error"] == "external checkpoint manifest is required"


def test_postchecks_rejects_smoke_report(tmp_path) -> None:
    checkpoint = tmp_path / "run" / "final"
    checkpoint.mkdir(parents=True)
    (checkpoint / "model.bin").write_bytes(b"x")
    write_checkpoint_manifest(checkpoint, tmp_path / "run" / "checkpoint_manifest.json")
    report = _report(10)
    report["mode"] = "smoke"
    report["model"] = {"kind": "smoke", "id": "stub"}
    record = run_postchecks(
        checkpoint,
        {},
        eval_report=report,
        checkpoint_manifest=tmp_path / "run" / "checkpoint_manifest.json",
    )
    assert not record["ok"]
    assert record["evidence"]["status"] == "invalid"


def test_postchecks_merge_called(tmp_path) -> None:
    checkpoint = tmp_path / "run" / "final"
    checkpoint.mkdir(parents=True)
    adapter = tmp_path / "run" / "adapter"
    adapter.mkdir()
    write_checkpoint_manifest(checkpoint, tmp_path / "run" / "checkpoint_manifest.json")
    config = {
        "model": {"id": "base"},
        "evaluation": {"merge_adapter": True, "selection_requires_eval": False},
    }
    calls = []

    def fake_merge(base, adapter_path, out):
        calls.append((base, adapter_path, out))
        return out

    def fake_eval(path):
        return _report(10)

    record = run_postchecks(
        checkpoint,
        config,
        adapter_dir=adapter,
        merge_fn=fake_merge,
        eval_fn=fake_eval,
        checkpoint_manifest=tmp_path / "run" / "checkpoint_manifest.json",
    )
    assert calls
    assert record["merge"]["status"] == "checked"
    assert record["merge"]["comparison"]["same_protocol"]


def test_forgetting_check_bounds() -> None:
    base, trained = _report(10), _report(8)
    good = forgetting_check(base, trained, ["instruct"], 2)
    bad = forgetting_check(base, trained, ["instruct"], 1)
    assert good["ok"] and not bad["ok"]


def test_select_requires_eval() -> None:
    candidates = [
        {"path": "a", "eval_report": _report(12), "train_loss": 0.1},
        {"path": "b", "eval_report": _report(15), "train_loss": 9.9},
    ]
    result = select_checkpoint(candidates, {"selection_requires_eval": True})
    assert result["selected"] == "b"
    assert result["train_loss_used"] is False

    with pytest.raises((ValueError, IntegrityError)):
        select_checkpoint(
            [{"path": "a", "train_loss": 0.1}],
            {"selection_requires_eval": True},
        )
