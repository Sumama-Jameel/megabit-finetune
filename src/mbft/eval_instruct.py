"""Grading for general instruction following with deterministic checks."""

from __future__ import annotations

from typing import Any

from .protocol import parse_tool_calls


def grade(case: dict, text: str, tools: list[dict]) -> dict[str, Any]:
    content = text.strip()
    expect = case.get("expect") or {}
    checks: dict[str, bool] = {}

    if "max_words" in expect:
        checks["max_words"] = len(content.split()) <= expect["max_words"]
    if "min_words" in expect:
        checks["min_words"] = len(content.split()) >= expect["min_words"]
    for token in expect.get("include") or []:
        checks[f"include:{token}"] = token.lower() in content.lower()
    for token in expect.get("exclude") or []:
        checks[f"exclude:{token}"] = token.lower() not in content.lower()
    if "starts_with" in expect:
        checks["starts_with"] = content.startswith(expect["starts_with"])
    if "ends_with" in expect:
        checks["ends_with"] = content.endswith(expect["ends_with"])
    if expect.get("lowercase"):
        checks["lowercase"] = content == content.lower()
    if expect.get("uppercase"):
        checks["uppercase"] = content == content.upper()
    if expect.get("no_tool_call"):
        checks["no_tool_call"] = not parse_tool_calls(
            text, case.get("parser_mode", "strict")
        )
    if "bullet_count" in expect:
        lines = [line for line in content.splitlines() if line.lstrip().startswith(("-", "*"))]
        checks["bullet_count"] = len(lines) == expect["bullet_count"]

    passed = bool(content) and all(checks.values()) if checks else bool(content)
    return {
        "id": case.get("id"),
        "checks": checks,
        "passed": passed,
    }
