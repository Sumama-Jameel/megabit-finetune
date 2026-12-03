"""CPT loss is masked to assistant turns and packing never splits a turn."""

from __future__ import annotations

import json

from mbft import corpus
from mbft.data_cpt import build as build_cpt
from mbft.protocol import Protocol


class FakeRenderer:
    """One token per character, the same text for every episode."""

    eos_id = 999

    def render_text(self, messages, tools=None) -> str:
        return (
            "<|im_start|>system\nsys<|im_end|>\n"
            '<|im_start|>user\nFix it<|im_end|>\n'
            '<|im_start|>assistant\n<tool_call>'
            '{"name": "read", "arguments": {}}</tool_call><|im_end|>\n'
            "<|im_start|>tool\ncontents<|im_end|>\n"
            "<|im_start|>assistant\nDone.<|im_end|>\n"
        )

    def tokenize_with_offsets(self, text):
        return list(range(len(text))), [(i, i + 1) for i in range(len(text))]


class TurnRenderer:
    """One token per character, text built from the messages as given."""

    eos_id = 999

    def render_text(self, messages, tools=None) -> str:
        return "".join(
            f"<|im_start|>{m['role']}\n{m.get('content') or ''}<|im_end|>\n"
            for m in messages
        )

    def tokenize_with_offsets(self, text):
        return list(range(len(text))), [(i, i + 1) for i in range(len(text))]


def _episode(tmp_path) -> corpus.Episode:
    directory = tmp_path / "episodes" / "case"
    directory.mkdir(parents=True)
    row = {
        "id": "megabit-case",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Fix it"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "name": "read",
                        "arguments": {},
                        "function": {"name": "read", "arguments": {}},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "name": "read", "content": "contents"},
            {"role": "assistant", "content": "Done."},
        ],
        "tools": [],
        "metadata": {
            "split": "action_only",
            "reasoning_available": False,
            "ends_with_final_answer": True,
        },
        "verification": {"passed": True},
    }
    path = directory / "case.sample.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    return corpus.load_episode(path)


def _multi_episode(tmp_path, pairs: int = 6, episode_id: str = "multi"):
    messages: list[dict] = [{"role": "system", "content": "sys"}]
    for _index in range(pairs):
        messages.append({"role": "user", "content": "u" * 30})
        messages.append({"role": "assistant", "content": "a" * 30})
    row = {
        "id": f"megabit-{episode_id}",
        "messages": messages,
        "tools": [],
        "metadata": {
            "split": "action_only",
            "reasoning_available": False,
            "ends_with_final_answer": True,
        },
        "verification": {"passed": True},
    }
    path = tmp_path / "episodes" / episode_id / f"{episode_id}.sample.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    return corpus.load_episode(path)


def test_cpt_masks_non_assistant_tokens(tmp_path) -> None:
    ep = _episode(tmp_path)
    manifest = build_cpt([ep], Protocol(), FakeRenderer(), tmp_path / "cpt")
    assert manifest["rows"] == 1
    assert manifest["loss"] == "assistant_only"
    assert manifest["supervised_tokens"] > 0
    assert manifest["masked_tokens"] > 0
    assert manifest["supervised_tokens"] < manifest["kept_tokens"]
    row = json.loads((tmp_path / "cpt" / "train.jsonl").read_text().strip())
    assert row["labels"] != row["input_ids"]
    assert any(label == -100 for label in row["labels"])
    assert any(label != -100 for label in row["labels"])
    assert row["input_ids"][-1] == 999
    assert row["labels"][-1] == 999
    # The tool result block is context, never a target.
    text = FakeRenderer().render_text(ep.messages, ep.tools)
    tool_start = text.index("<|im_start|>tool")
    after_tool = text.index("<|im_start|>assistant", tool_start)
    assert after_tool > tool_start
    assert all(label == -100 for label in row["labels"][tool_start:after_tool])


def test_cpt_skips_oversized_system(tmp_path) -> None:
    ep = _episode(tmp_path)
    # The system block alone is longer than this budget, so the row is refused
    # with a reason instead of shipping a masked stub.
    manifest = build_cpt([ep], Protocol(max_len=8), FakeRenderer(), tmp_path / "cpt")
    assert manifest["rows"] == 0
    assert manifest["episodes_skipped"][0]["reason"] in {
        "system_too_long",
        "turn_too_long",
        "no_user_turn_fits",
    }


def test_cpt_packs_whole_turns(tmp_path) -> None:
    ep = _multi_episode(tmp_path, pairs=6)
    protocol = Protocol(max_len=170)
    manifest = build_cpt([ep], protocol, TurnRenderer(), tmp_path / "cpt")
    assert manifest["rows"] == 1
    assert manifest["turns_dropped"] > 0
    row = json.loads((tmp_path / "cpt" / "train.jsonl").read_text().strip())
    assert len(row["input_ids"]) <= protocol.max_len
    assert len(row["labels"]) == len(row["input_ids"])
    assert row["input_ids"][0] == 0
    assert all(label == -100 for label in row["labels"][:32])
    assert manifest["supervised_tokens"] > 0


def test_cpt_records_dropped_turns(tmp_path) -> None:
    ep = _multi_episode(tmp_path, pairs=6)
    protocol = Protocol(max_len=170)
    manifest = build_cpt([ep], protocol, TurnRenderer(), tmp_path / "cpt")
    row = json.loads((tmp_path / "cpt" / "train.jsonl").read_text().strip())
    dropped_turns = row["dropped_turns"]
    assert isinstance(dropped_turns, list)
    assert len(dropped_turns) == manifest["turns_dropped"]
    assert len(dropped_turns) > 0
    assert dropped_turns == sorted(set(dropped_turns))
    assert all(isinstance(index, int) for index in dropped_turns)
