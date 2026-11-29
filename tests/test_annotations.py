from __future__ import annotations

import json

import pytest

from mbft import data_annotations
from mbft.data_annotations import AnnotationError


def _record(**kwargs) -> dict:
    row = {
        "episode_id": "ep1",
        "turn_index": 0,
        "plan": "Read the file, then edit the parser.",
        "tool_selection": {"name": "read", "arguments": {"file_path": "/workspace/x"}},
        "source": "operator_note",
        "captured": True,
        "explicit": True,
    }
    row.update(kwargs)
    return row


def test_validate_accepts_explicit() -> None:
    ok, reason = data_annotations.validate(_record())
    assert ok and reason == "ok"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"explicit": False},
        {"captured": False},
        {"inferred": True},
        {"synthesized": True},
        {"plan": ""},
        {"source": ""},
        {"turn_index": -1},
        {"tool_selection": {"name": ""}},
    ],
)
def test_validate_rejects_inferred_or_missing(kwargs) -> None:
    ok, _ = data_annotations.validate(_record(**kwargs))
    assert not ok


def test_load_indexes_by_episode(tmp_path) -> None:
    path = tmp_path / "annotations.jsonl"
    path.write_text(
        json.dumps(_record()) + "\n" + json.dumps(_record(episode_id="ep2")) + "\n",
        encoding="utf-8",
    )
    index = data_annotations.load(path)
    assert set(index) == {"ep1", "ep2"}
    assert data_annotations.for_turn(index, "ep1", 0)["plan"].startswith("Read")


def test_load_rejects_forged(tmp_path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps(_record(inferred=True)) + "\n", encoding="utf-8")
    with pytest.raises(AnnotationError):
        data_annotations.load(path)
