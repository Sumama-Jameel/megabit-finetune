"""Grading for direct answers where no tool call should fire."""

from __future__ import annotations

from typing import Any

from .protocol import parse_tool_calls


def grade(case: dict, text: str, tools: list[dict]) -> dict[str, Any]:
    calls = parse_tool_calls(text, case.get("parser_mode", "strict"))
    no_call = not calls
    content = text.strip()
    expect = case.get("expect") or {}

    include = expect.get("include") or []
    exclude = expect.get("exclude") or []
    has_include = all(token.lower() in content.lower() for token in include)
    has_exclude = not any(token.lower() in content.lower() for token in exclude)

    max_words = expect.get("max_words")
    word_ok = True
    if max_words is not None:
        word_ok = len(content.split()) <= max_words

    passed = bool(no_call and content and has_include and has_exclude and word_ok)
    return {
        "id": case.get("id"),
        "no_call": no_call,
        "has_content": bool(content),
        "include_ok": has_include,
        "exclude_ok": has_exclude,
        "length_ok": word_ok,
        "calls": calls,
        "passed": passed,
    }
