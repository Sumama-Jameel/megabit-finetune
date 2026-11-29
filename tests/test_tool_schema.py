from __future__ import annotations

from mbft.tool_schema import validate_call

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "todo_write",
            "parameters": {
                "type": "object",
                "properties": {
                    "todos": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "integer"},
                                "title": {"type": "string"},
                                "status": {
                                    "type": "string",
                                    "enum": ["pending", "done"],
                                },
                            },
                            "required": ["id", "title", "status"],
                            "additionalProperties": False,
                        },
                    }
                },
                "required": ["todos"],
                "additionalProperties": False,
            },
        },
    }
]


def test_valid_nested_call() -> None:
    ok, reason = validate_call(
        "todo_write", {"todos": [{"id": 1, "title": "x", "status": "pending"}]}, TOOLS
    )
    assert ok and reason == "ok"


def test_invalid_nested_call_is_rejected() -> None:
    ok, reason = validate_call(
        "todo_write", {"todos": [{"content": "x", "status": "pending"}]}, TOOLS
    )
    assert not ok
    assert reason.startswith("schema:")


def test_extra_property_is_rejected() -> None:
    ok, _ = validate_call(
        "todo_write",
        {"todos": [{"id": 1, "title": "x", "status": "pending"}], "extra": 1},
        TOOLS,
    )
    assert not ok
