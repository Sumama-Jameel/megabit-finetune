"""Tool-call schema validation shared by the data builders and the evaluator."""

from __future__ import annotations

from typing import Any

from .corpus import Episode, normalize_call, tool_calls
from .tool_schema import tools_by_name, validate_call


def required_by_name(tools: list[dict[str, Any]]) -> dict[str, list[str]]:
    return {
        name: list((function.get("parameters") or {}).get("required") or [])
        for name, function in tools_by_name(tools).items()
        if isinstance(function.get("parameters"), dict)
    }


def schema_ok(
    name: Any, arguments: Any, tools: list[dict[str, Any]]
) -> tuple[bool, str]:
    return validate_call(name, arguments, tools)


def check_message(message: dict[str, Any], tools: list[dict[str, Any]]) -> list[str]:
    problems: list[str] = []
    calls = message.get("tool_calls") or []
    if not isinstance(calls, list):
        return ["tool_calls_not_list"]
    for index, call in enumerate(calls):
        try:
            normalized = normalize_call("<message>", call)
        except ValueError as exc:
            problems.append(f"call {index}: {exc}")
            continue
        ok, reason = schema_ok(normalized["name"], normalized["arguments"], tools)
        if not ok:
            problems.append(f"call {index}: {reason}")
    return problems


def validate_episode(episode: Episode) -> dict[str, Any]:
    problems: list[str] = []
    tool_use = 0
    no_tool = 0
    for index, message in enumerate(episode.messages):
        if message.get("role") != "assistant":
            continue
        calls = message.get("tool_calls") or []
        if not isinstance(calls, list):
            problems.append(f"message {index}: tool_calls_not_list")
            continue
        if calls:
            tool_use += 1
            for problem in check_message(message, episode.tools):
                problems.append(f"message {index}: {problem}")
        else:
            content = message.get("content")
            if content is not None and not isinstance(content, str):
                problems.append(f"message {index}: content_not_string")
            elif isinstance(content, str) and content.strip():
                no_tool += 1
    return {
        "ok": not problems,
        "problems": problems,
        "tool_use_turns": tool_use,
        "no_tool_turns": no_tool,
    }


def call_count(episode: Episode) -> int:
    return sum(len(tool_calls(message)) for message in episode.messages)
