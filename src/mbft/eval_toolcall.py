"""Tool-call grading: schema, selection, and arguments as separate verdicts."""

from __future__ import annotations

from typing import Any

from .protocol import parse_tool_calls
from .validate import schema_ok


def grade(case: dict, text: str, tools: list[dict]) -> dict[str, Any]:
    mode = case.get("parser_mode", "strict")
    calls = parse_tool_calls(text, mode)
    expect = case.get("expect") or {}
    first = calls[0] if calls else None

    expected_tool = expect.get("tool")
    no_call = expect.get("no_call") is True
    if no_call:
        schema_valid = not calls
        selected = not calls
        args_correct = not calls
    else:
        schema_valid = bool(calls) and all(
            schema_ok(c["name"], c["arguments"], tools)[0] for c in calls
        )
        selected = first is not None and first["name"] == expected_tool
        args_correct = False
        if first is not None and selected:
            required = expect.get("args") or {}
            args = first["arguments"]
            args_correct = all(args.get(k) == v for k, v in required.items())
            absent = expect.get("args_absent") or []
            args_correct = args_correct and all(k not in args for k in absent)

    max_calls = expect.get("max_calls", 1)
    no_extra = len(calls) <= max_calls

    passed = schema_valid and selected and args_correct and no_extra
    return {
        "id": case.get("id"),
        "category": case.get("category"),
        "schema_valid": schema_valid,
        "tool_selected": selected,
        "args_correct": args_correct,
        "no_extra_calls": no_extra,
        "calls": calls,
        "passed": passed,
    }
