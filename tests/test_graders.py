from __future__ import annotations

from mbft import eval_instruct, eval_notool, eval_recovery, eval_toolcall
from mbft.protocol import TAG_CLOSE, TAG_OPEN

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
    }
]


def _call(name, args):
    return TAG_OPEN + "\n" + __import__("json").dumps({"name": name, "arguments": args}) + "\n" + TAG_CLOSE


def test_toolcall_all_legs() -> None:
    case = {
        "id": "x",
        "expect": {"tool": "read", "args": {"file_path": "/x"}},
    }
    good = eval_toolcall.grade(case, _call("read", {"file_path": "/x"}), TOOLS)
    assert good["schema_valid"] and good["tool_selected"] and good["args_correct"]
    assert good["passed"]

    wrong_tool = eval_toolcall.grade(case, _call("bash", {"file_path": "/x"}), TOOLS)
    assert not wrong_tool["tool_selected"]
    assert not wrong_tool["passed"]

    wrong_args = eval_toolcall.grade(case, _call("read", {"file_path": "/y"}), TOOLS)
    assert not wrong_args["args_correct"]

    bad_schema = eval_toolcall.grade(case, _call("read", {}), TOOLS)
    assert not bad_schema["schema_valid"]


def test_toolcall_no_call() -> None:
    case = {"id": "n", "expect": {"no_call": True}}
    result = eval_toolcall.grade(case, "Here is the answer.", TOOLS)
    assert result["passed"]


def test_recovery() -> None:
    case = {"id": "r", "fail": {"name": "read", "args": {"file_path": "/bad"}}, "hint": "fixed"}
    repeat = eval_recovery.grade(case, _call("read", {"file_path": "/bad"}), TOOLS)
    assert not repeat["passed"]
    assert repeat["reason"] == "repeat_fail"

    retry = eval_recovery.grade(case, _call("read", {"file_path": "/fixed"}), TOOLS)
    assert retry["passed"]
    assert retry["hint_hit"]


def test_notool() -> None:
    case = {"id": "n", "expect": {"include": ["paris"], "max_words": 10}}
    good = eval_notool.grade(case, "The capital is Paris.", TOOLS)
    assert good["passed"]
    with_call = eval_notool.grade(case, _call("read", {"file_path": "/x"}), TOOLS)
    assert not with_call["passed"]


def test_instruct() -> None:
    case = {"id": "i", "expect": {"max_words": 2, "include": ["yes"], "no_tool_call": True}}
    good = eval_instruct.grade(case, "yes please", TOOLS)
    assert good["passed"]
    bad = eval_instruct.grade(case, "yes please more words here", TOOLS)
    assert not bad["passed"]
