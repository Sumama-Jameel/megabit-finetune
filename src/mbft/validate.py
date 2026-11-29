"""Tool-call schema validation shared by the data builders and the evaluator."""

from __future__ import annotations

from typing import Any

from .corpus import Episode, normalize_call, tool_calls

_TYPE_CHECKS: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
}


def tools_by_name(tools: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for tool in tools or []:
        function = tool.get("function") or {}
        name = function.get("name")
        if isinstance(name, str) and name:
            out[name] = function
    return out


def required_by_name(tools: list[dict[str, Any]]) -> dict[str, list[str]]:
    return {
        name: list((function.get("parameters") or {}).get("required") or [])
        for name, function in tools_by_name(tools).items()
    }


def schema_ok(
    name: Any, arguments: Any, tools: list[dict[str, Any]]
) -> tuple[bool, str]:
    functions = tools_by_name(tools)
    if not isinstance(name, str) or name not in functions:
        return False, "unknown_tool"
    if not isinstance(arguments, dict):
        return False, "args_not_object"
    function = functions[name]
    parameters = function.get("parameters") or {}
    properties = parameters.get("properties") or {}
    required = parameters.get("required") or []
    for key in required:
        if key not in arguments:
            return False, f"missing_required:{key}"
    for key, value in arguments.items():
        spec = properties.get(key)
        if not isinstance(spec, dict):
            continue
        expected = spec.get("type")
        checks = _TYPE_CHECKS.get(expected or "")
        if checks is None:
            continue
        if expected in ("integer", "number") and isinstance(value, bool):
            return False, f"type:{key}"
        if not isinstance(value, checks):
            return False, f"type:{key}"
    return True, "ok"


def check_message(message: dict[str, Any], tools: list[dict[str, Any]]) -> list[str]:
    problems: list[str] = []
    for index, call in enumerate(message.get("tool_calls") or []):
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
        if calls:
            tool_use += 1
            for problem in check_message(message, episode.tools):
                problems.append(f"message {index}: {problem}")
        elif (message.get("content") or "").strip():
            no_tool += 1
    return {
        "ok": not problems,
        "problems": problems,
        "tool_use_turns": tool_use,
        "no_tool_turns": no_tool,
    }


def call_count(episode: Episode) -> int:
    return sum(len(tool_calls(message)) for message in episode.messages)
