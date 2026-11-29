from __future__ import annotations

import json

import pytest

from mbft.checkpoint import (
    run_postchecks,
    select_checkpoint,
    verify_checkpoint,
    sha256_file,
    forgetting_check,
)


def _report(passed: int) -> dict:
    return {
        "protocol_hash": "p",
        "benchmarks_hash": "b",
        "legs": {
            "toolcall": {"passed": passed},
            "instruct": {"passed": passed},
            "coding": {"passed": passed},
        },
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
    config = {
        "model": {"id": "base"},
        "evaluation": {
            "general_legs": ["instruct", "coding"],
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
    )
    assert record["ok"]
    assert record["checkpoint"]["ok"]
    assert record["selection"]["basis"] == "evaluation"
    path = tmp_path / "run" / "verification.json"
    assert path.is_file()
    assert json.loads(path.read_text())["ok"]


def test_postchecks_merge_called(tmp_path) -> None:
    checkpoint = tmp_path / "run" / "final"
    checkpoint.mkdir(parents=True)
    adapter = tmp_path / "run" / "adapter"
    adapter.mkdir()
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

    with pytest.raises(ValueError):
        select_checkpoint(
            [{"path": "a", "train_loss": 0.1}],
            {"selection_requires_eval": True},
        )
