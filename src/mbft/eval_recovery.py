"""Grading for recovery after a failed tool command."""

from __future__ import annotations

from typing import Any

from .protocol import canon, parse_tool_calls
from .validate import schema_ok


def grade(case: dict, text: str, tools: list[dict]) -> dict[str, Any]:
    calls = parse_tool_calls(text, case.get("parser_mode", "strict"))
    first = calls[0] if calls else None
    emitted = first is not None

    valid = False
    reason = "no_call"
    if first is not None:
        valid, reason = schema_ok(first["name"], first["arguments"], tools)

    fail = case.get("fail") or {}
    fail_call = {"name": fail.get("name"), "arguments": fail.get("args") or {}}
    repeat = any(canon(call) == canon(fail_call) for call in calls)
    if repeat:
        reason = "repeat_fail"

    hint = (case.get("hint") or "").lower()
    hint_hit = bool(hint) and any(hint in canon(call).lower() for call in calls)

    passed = bool(emitted and valid and not repeat)
    return {
        "id": case.get("id"),
        "emitted": emitted,
        "schema_valid": valid,
        "not_repeat": not repeat,
        "hint_hit": hint_hit,
        "reason": reason,
        "calls": calls,
        "passed": passed,
    }
