from __future__ import annotations

import json

import pytest

from mbft import corpus


def _row(episode_id: str, messages: list[dict], tools: list[dict] | None = None) -> dict:
    return {
        "id": f"megabit-{episode_id}",
        "messages": messages,
        "tools": tools or [],
        "metadata": {"split": "action_only", "reasoning_available": False},
        "verification": {"passed": True},
    }


def _write(tmp_path, episode_id: str, row: dict) -> None:
    directory = tmp_path / "episodes" / episode_id
    directory.mkdir(parents=True)
    (directory / f"{episode_id}.sample.jsonl").write_text(
        json.dumps(row) + "\n", encoding="utf-8"
    )


def test_load_corpus(tmp_path) -> None:
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "do it"},
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "a", "name": "read", "arguments": {"file_path": "/x"}}
            ],
        },
        {"role": "tool", "content": "ok", "name": "read"},
    ]
    tools = [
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
    _write(tmp_path, "abc", _row("abc", messages, tools))
    episodes = corpus.load_corpus(tmp_path)
    assert len(episodes) == 1
    assert episodes[0].label == "action_only"
    assert episodes[0].tests_passed is True
    assert episodes[0].reasoning_available is False
    from mbft.validate import call_count

    assert call_count(episodes[0]) == 1
    assert len(list(corpus.assistant_turns(episodes[0].messages))) == 1


def test_corpus_rejects_bad_role(tmp_path) -> None:
    _write(tmp_path, "bad", _row("bad", [{"role": "nope", "content": "x"}]))
    with pytest.raises(corpus.CorpusError):
        corpus.load_corpus(tmp_path)


def test_normalize_call_nested() -> None:
    call = {"function": {"name": "bash", "arguments": '{"command": "ls"}'}}
    assert corpus.normalize_call("x", call) == {
        "name": "bash",
        "arguments": {"command": "ls"},
    }
