from __future__ import annotations

import json

from mbft import corpus
from mbft.data_cpt import build as build_cpt
from mbft.data_sft import build as build_sft
from mbft.protocol import Protocol


class FakeRenderer:
    eos_id = 999

    def render_ids(self, messages, tools=None, add_generation_prompt=False) -> list[int]:
        return [1] * 12

    def render_text(self, messages, tools=None) -> str:
        return (
            "<|im_start|>system\nsys<|im_end|>\n"
            "<|im_start|>user\nquestion<|im_end|>\n"
            "<|im_start|>assistant\n<tool_call>\n"
            '{"name": "read", "arguments": {"file_path": "/x"}}\n'
            "</tool_call><|im_end|>\n"
        )

    def tokenize_with_offsets(self, text):
        # one token per character, offsets match character positions
        return list(range(len(text))), [(i, i + 1) for i in range(len(text))]


def _episode(tmp_path, label="action_only", episode_id="abc"):
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "question"},
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "a", "name": "read", "arguments": {"file_path": "/x"}}
            ],
        },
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
    row = {
        "id": f"megabit-{episode_id}",
        "messages": messages,
        "tools": tools,
        "metadata": {"split": label, "reasoning_available": False, "ends_with_final_answer": True},
        "verification": {"passed": True},
    }
    path = tmp_path / "episodes" / episode_id / f"{episode_id}.sample.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    return corpus.load_episode(path)


def test_cpt_builder(tmp_path) -> None:
    ep = _episode(tmp_path)
    protocol = Protocol(max_len=20, crop_head=10, crop_tail=10)
    manifest = build_cpt([ep], protocol, FakeRenderer(), tmp_path / "cpt")
    assert manifest["rows"] == 1
    assert manifest["kept_tokens"] == 13  # 12 ids + eos
    assert manifest["dropped_tokens"] == 0
    row = json.loads((tmp_path / "cpt" / "train.jsonl").read_text().strip())
    assert row["labels"] == row["input_ids"]
    assert row["input_ids"][-1] == 999


def test_cpt_builder_truncation(tmp_path) -> None:
    ep = _episode(tmp_path)
    protocol = Protocol(max_len=6, crop_head=3, crop_tail=3)
    manifest = build_cpt([ep], protocol, FakeRenderer(), tmp_path / "cpt")
    assert manifest["truncated_rows"] == 1
    assert manifest["dropped_tokens"] == 7
    assert manifest["kept_source_tokens"] + manifest["dropped_tokens"] == 12
    assert manifest["coverage"] <= 1.0


def test_cpt_excludes_non_trainable(tmp_path) -> None:
    ep = _episode(tmp_path, label="research_only")
    protocol = Protocol()
    manifest = build_cpt([ep], protocol, FakeRenderer(), tmp_path / "cpt")
    assert manifest["rows"] == 0
    assert manifest["episodes_excluded"][0]["reason"] == "research_only"


def test_cpt_includes_documented_optional_rows(tmp_path) -> None:
    first = _episode(tmp_path, label="network_dependent", episode_id="net")
    second = _episode(tmp_path, label="quarantine_test_only", episode_id="testonly")
    protocol = Protocol()
    manifest = build_cpt([first, second], protocol, FakeRenderer(), tmp_path / "cpt")
    assert manifest["rows"] == 2
    flags = {row["label"]: row for row in manifest["optional_rows"]}
    assert flags["network_dependent"]["flag"] == "network_for_tests"
    assert flags["quarantine_test_only"]["flag"] == "non_coding_action"
    rows = [
        json.loads(line)
        for line in (tmp_path / "cpt" / "train.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert any(row.get("network_for_tests") for row in rows)
    assert any(row.get("non_coding_action") for row in rows)


def test_sft_consumes_explicit_annotations(tmp_path) -> None:
    ep = _episode(tmp_path, episode_id="annotated")
    record = {
        "episode_id": "megabit-annotated",
        "turn_index": 0,
        "plan": "Read then edit.",
        "tool_selection": {"name": "read", "arguments": {"file_path": "/x"}},
        "source": "operator_note",
        "captured": True,
        "explicit": True,
    }
    manifest = build_sft(
        [ep],
        Protocol(),
        FakeRenderer(),
        tmp_path / "sft",
        annotations={"megabit-annotated": [record]},
    )
    assert manifest["plan_annotations"] == 1
    assert manifest["tool_selection_annotations"] == 1
    assert manifest["invented_annotations"] == 0
    row = json.loads((tmp_path / "sft" / "train.jsonl").read_text().strip())
    assert row["plan_annotation"] == "Read then edit."
    assert row["tool_selection_annotation"]["name"] == "read"


def test_sft_builder_masks_prefix(tmp_path) -> None:
    ep = _episode(tmp_path)
    protocol = Protocol()
    manifest = build_sft([ep], protocol, FakeRenderer(), tmp_path / "sft")
    assert manifest["rows"] == 1
    assert manifest["tool_use_rows"] == 1
    row = json.loads((tmp_path / "sft" / "train.jsonl").read_text().strip())
    assert row["kind"] == "tool_use"
    prefix = row["labels"][: row["context_tokens"]]
    assert prefix == [-100] * row["context_tokens"]
    assert row["labels"][-1] == row["input_ids"][-1]
