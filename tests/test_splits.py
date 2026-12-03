from __future__ import annotations

import pytest

from mbft import splits


def test_assign_is_deterministic_and_disjoint() -> None:
    ids = [f"ep-{i:03d}" for i in range(30)]
    a = splits.assign(ids, seed=1, eval_count=5, val_count=3)
    b = splits.assign(list(reversed(ids)), seed=1, eval_count=5, val_count=3)
    assert a == b
    assert len(a["train"]) == 22
    assert len(a["val"]) == 3
    assert len(a["eval"]) == 5
    splits.assert_disjoint(a)


def test_assign_rejects_overlap() -> None:
    with pytest.raises(ValueError):
        splits.assign(["a", "b"], seed=1, eval_count=2, val_count=1)


def test_split_hash_changes() -> None:
    a = splits.assign(["a", "b", "c"], seed=1, eval_count=1, val_count=1)
    b = splits.assign(["a", "b", "c"], seed=2, eval_count=1, val_count=1)
    assert splits.split_hash(a) != splits.split_hash(b)


def test_build_excludes_research_only() -> None:
    from pathlib import Path

    from mbft import corpus, leakage

    research = corpus.Episode(
        id="r", messages=[], tools=[],
        metadata={"split": "research_only"}, verification={}, path=Path("."),
    )
    normal = corpus.Episode(
        id="t", messages=[], tools=[],
        metadata={"split": "action_only"}, verification={}, path=Path("."),
    )
    payload = splits.build([research, normal], seed=1, eval_count=0, val_count=0)
    groups = payload["splits"]
    ids = list(groups["train"]) + list(groups["val"]) + list(groups["eval"])  # type: ignore[index]
    assert "r" not in ids
    assert ids == ["t"]
    splits.assert_disjoint(groups)  # type: ignore[arg-type]
    audit = leakage.audit([research, normal], payload, None)
    assert audit["ok"] is True
    assert audit["problems"] == []
