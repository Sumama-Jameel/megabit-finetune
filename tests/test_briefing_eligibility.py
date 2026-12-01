from __future__ import annotations

import json
from pathlib import Path

from mbft import corpus
from mbft.data_cpt import eligible as cpt_eligible
from mbft.data_sft import build as build_sft
from mbft.protocol import Protocol


class Renderer:
    def render_text(self, messages, tools=None) -> str:
        return "<|im_start|>assistant\nanswer<|im_end|>\n"

    def tokenize_with_offsets(self, text):
        return list(range(len(text))), [(index, index + 1) for index in range(len(text))]


def _episode(tmp_path: Path, eligible: bool) -> corpus.Episode:
    directory = tmp_path / "episodes" / "case"
    evidence = directory / "evidence"
    evidence.mkdir(parents=True)
    row = {
        "id": "megabit-case",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "answer"},
        ],
        "tools": [],
        "metadata": {"split": "action_only"},
        "verification": {"passed": True},
    }
    path = directory / "case.sample.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    (evidence / "briefing_policy.json").write_text(
        json.dumps(
            {
                "sft_eligible": eligible,
                "git_guidance": "false_git_useless" if not eligible else "ok",
            }
        ),
        encoding="utf-8",
    )
    return corpus.load_episode(path)


def test_briefing_policy_is_attached(tmp_path: Path) -> None:
    episode = _episode(tmp_path, False)
    assert episode.briefing_ineligible is True
    assert episode.metadata["sft_eligible"] is False


def test_ineligible_episode_is_skipped_by_sft(tmp_path: Path) -> None:
    episode = _episode(tmp_path, False)
    manifest = build_sft([episode], Protocol(), Renderer(), tmp_path / "sft")
    assert manifest["rows"] == 0
    assert manifest["episodes_skipped"][0]["reason"] == "briefing_ineligible"


def test_ineligible_episode_is_skipped_by_cpt(tmp_path: Path) -> None:
    episode = _episode(tmp_path, False)
    kept, excluded = cpt_eligible([episode])
    assert kept == []
    assert excluded[0]["reason"] == "briefing_ineligible"
