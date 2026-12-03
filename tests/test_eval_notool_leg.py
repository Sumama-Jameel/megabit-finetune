"""The no-tool leg must offer no tools and ask for a direct answer."""

from __future__ import annotations

from mbft import eval_run
from mbft.protocol import Protocol


def test_notool_leg_offers_no_tools_and_a_direct_system_prompt() -> None:
    seen: list[tuple[list[dict], str]] = []

    class Model:
        def generate(self, messages, tools, max_new_tokens, case=None) -> str:
            seen.append((list(tools or []), messages[0]["content"]))
            return "4"

    fixtures = {
        "notool": [
            {"id": "n1", "prompt": "What is 2+2?", "expect": {"include": ["4"]}}
        ]
    }
    legs = eval_run.run_legs(
        Model(), Protocol(), fixtures, [{"name": "read"}], system=eval_run.DEFAULT_SYSTEM
    )
    assert legs["notool"]["total"] == 1
    assert legs["notool"]["passed"] == 1
    assert legs["notool"]["status"] == "ran"
    assert seen == [([], eval_run.NO_TOOL_SYSTEM)]


def test_notool_leg_fails_a_tool_call() -> None:
    class CallingModel:
        def generate(self, messages, tools, max_new_tokens, case=None) -> str:
            return '<tool_call>{"name": "read", "arguments": {}}</tool_call>'

    fixtures = {
        "notool": [
            {"id": "n1", "prompt": "What is 2+2?", "expect": {"include": ["4"]}}
        ]
    }
    legs = eval_run.run_legs(
        CallingModel(), Protocol(), fixtures, [], system=eval_run.DEFAULT_SYSTEM
    )
    assert legs["notool"]["passed"] == 0
    assert legs["notool"]["failures"][0]["no_call"] is False
