from __future__ import annotations

import json

from mbft import corpus
from mbft.data_cpt import build as build_cpt
from mbft.data_sft import build as build_sft
from mbft.protocol import Protocol


class LongRenderer:
    eos_id = 999

    def render_ids(self, messages, tools=None, add_generation_prompt=False) -> list[int]:
        return [1] * 20

    def render_text(self, messages, tools=None) -> str:
        prefix = "x" * 200
        return (
            f"<|im_start|>system\n{prefix}<|im_end|>\n"
            "<|im_start|>user\nquestion<|im_end|>\n"
            "<|im_start|>assistant\nanswer<|im_end|>\n"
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
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "answer"},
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


def test_sft_never_exceeds_max_len(tmp_path) -> None:
    protocol = Protocol(max_len=40, crop_head=100, crop_tail=0)
    manifest = build_sft([_episode(tmp_path)], protocol, LongRenderer(), tmp_path / "sft")
    assert manifest["rows"] == 1
    row = json.loads((tmp_path / "sft" / "train.jsonl").read_text().strip())
    assert len(row["input_ids"]) == 40
    assert len(row["labels"]) == 40


def test_cpt_coverage_never_exceeds_one(tmp_path) -> None:
    protocol = Protocol(max_len=12, crop_head=6, crop_tail=6)
    manifest = build_cpt([_episode(tmp_path)], protocol, LongRenderer(), tmp_path / "cpt")
    assert manifest["coverage"] <= 1.0
    # The system block alone is longer than the budget, so no structurally
    # valid suffix exists and the row is refused with a reason.
    assert manifest["rows"] == 0
    assert manifest["episodes_skipped"][0]["reason"] == "system_too_long"


def test_cpt_accounts_every_source_token(tmp_path) -> None:
    class ShortRenderer(LongRenderer):
        def render_text(self, messages, tools=None) -> str:
            return (
                "<|im_start|>system\nsys<|im_end|>\n"
                "<|im_start|>user\nquestion<|im_end|>\n"
                "<|im_start|>assistant\nanswer<|im_end|>\n"
            )

    manifest = build_cpt(
        [_episode(tmp_path)], Protocol(max_len=200), ShortRenderer(), tmp_path / "cpt"
    )
    assert manifest["rows"] == 1
    assert (
        manifest["kept_source_tokens"] + manifest["dropped_tokens"]
        == manifest["total_source_tokens"]
    )
    assert manifest["supervised_tokens"] + manifest["masked_tokens"] == manifest[
        "kept_tokens"
    ]
