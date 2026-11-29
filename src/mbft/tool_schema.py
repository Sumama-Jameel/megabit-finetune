"""Tool schema validation against the recorded JSON Schema definitions."""

from __future__ import annotations

from typing import Any

from jsonschema import Draft202012Validator, SchemaError


def tools_by_name(tools: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        function = tool.get("function")
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        if isinstance(name, str) and name:
            result[name] = function
    return result


def validate_call(
    name: Any, arguments: Any, tools: list[dict[str, Any]]
) -> tuple[bool, str]:
    functions = tools_by_name(tools)
    if not isinstance(name, str) or name not in functions:
        return False, "unknown_tool"
    if not isinstance(arguments, dict):
        return False, "args_not_object"
    function = functions[name]
    parameters = function.get("parameters")
    if not isinstance(parameters, dict):
        parameters = {"type": "object"}
    try:
        validator = Draft202012Validator(parameters)
        validator.validate(arguments)
    except SchemaError as exc:
        return False, f"bad_schema:{exc.message[:120]}"
    except Exception as exc:
        path = ".".join(str(part) for part in getattr(exc, "path", []) or [])
        message = getattr(exc, "message", str(exc))
        return False, f"schema:{path}:{message[:120]}" if path else f"schema:{message[:120]}"
    return True, "ok"
