"""Explicit plan and tool-selection annotations.

This module never infers, reconstructs, or invents anything. A record is
accepted only when it says it was captured explicitly from a real session.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class AnnotationError(ValueError):
    """An annotation record is malformed or claims to be inferred."""


def validate(record: dict[str, Any]) -> tuple[bool, str]:
    if record.get("explicit") is not True:
        return False, "not_explicit"
    if record.get("captured") is not True:
        return False, "not_captured"
    if record.get("inferred") is True or record.get("synthesized") is True:
        return False, "claimed_inference"
    if not str(record.get("episode_id") or "").strip():
        return False, "missing_episode_id"
    if not str(record.get("source") or "").strip():
        return False, "missing_source"
    plan = str(record.get("plan") or "").strip()
    if not plan:
        return False, "missing_plan"
    raw_turn = record.get("turn_index")
    if not isinstance(raw_turn, (int, str)):
        return False, "bad_turn_index"
    try:
        turn = int(raw_turn)
    except (TypeError, ValueError):
        return False, "bad_turn_index"
    if turn < 0:
        return False, "bad_turn_index"

    tool = record.get("tool_selection")
    if tool is not None:
        if not isinstance(tool, dict):
            return False, "bad_tool_selection"
        if not str(tool.get("name") or "").strip():
            return False, "bad_tool_selection"
        if not isinstance(tool.get("arguments") or {}, dict):
            return False, "bad_tool_selection"
    return True, "ok"


def load(path: str | Path) -> dict[str, list[dict[str, Any]]]:
    """Load a sidecar JSONL file and index records by episode id."""

    path = Path(path)
    if not path.is_file():
        return {}
    out: dict[str, list[dict[str, Any]]] = {}
    for line in path.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except Exception as exc:
            raise AnnotationError(f"{path}: invalid json: {exc}") from exc
        if not isinstance(record, dict):
            raise AnnotationError(f"{path}: record must be an object")
        ok, reason = validate(record)
        if not ok:
            raise AnnotationError(f"{path}: {reason}")
        episode_id = str(record["episode_id"])
        out.setdefault(episode_id, []).append(record)
    return out


def _keys(episode_id: str) -> list[str]:
    keys = [episode_id]
    if episode_id.startswith("megabit-"):
        keys.append(episode_id[len("megabit-"):])
    else:
        keys.append("megabit-" + episode_id)
    return keys


def for_turn(
    index: dict[str, list[dict[str, Any]]], episode_id: str, turn_index: int
) -> dict[str, Any] | None:
    records: list[dict[str, Any]] = []
    for key in _keys(episode_id):
        records.extend(index.get(key, []))
    for record in records:
        if int(record.get("turn_index") or 0) == turn_index:
            return record
    return None
