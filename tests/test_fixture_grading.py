from __future__ import annotations

import json

from mbft.eval_recovery import grade as grade_recovery
from mbft.eval_run import run_legs
from mbft.protocol import TAG_CLOSE, TAG_OPEN, Protocol

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "parameters": {
                "type": "object",
                "properties": {"file_path": {"type": "string"}},
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
]


class Recorder:
    def __init__(self) -> None:
        self.tools: list[dict] = []
        self.parser_mode: str | None = None

    def generate(self, messages, tools, max_new_tokens, case=None):
        self.tools = tools or []
        self.parser_mode = (case or {}).get("parser_mode")
        return (
            TAG_OPEN
            + "\n"
            + json.dumps({"name": "read", "arguments": {"file_path": "/x"}})
            + "\n"
            + TAG_CLOSE
        )


def test_parser_mode_and_case_tools_are_used() -> None:
    protocol = Protocol(parser_mode="tolerant")
    case = {
        "id": "tc-one",
        "prompt": "read /x",
        "tools": ["read"],
        "expect": {"tool": "read", "args": {"file_path": "/x"}},
    }
    model = Recorder()
    legs = run_legs(
        model,
        protocol,
        {"toolcall": [case]},
        TOOLS,
        system="system",
    )
    assert model.parser_mode == "tolerant"
    assert [tool["function"]["name"] for tool in model.tools] == ["read"]
    assert legs["toolcall"]["passed"] == 1


def test_real_recovery_repeat_is_rejected() -> None:
    case = {
        "id": "rec-real",
        "fail": {
            "name": "read",
            "arguments": {"file_path": "/workspace/bad.py"},
        },
        "hint": "fixed",
    }
    text = (
        TAG_OPEN
        + "\n"
        + json.dumps({"name": "read", "arguments": {"file_path": "/workspace/bad.py"}})
        + "\n"
        + TAG_CLOSE
    )
    result = grade_recovery(case, text, TOOLS)
    assert result["not_repeat"] is False
    assert result["passed"] is False
