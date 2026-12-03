"""Corpus counts. Asserted when `MBFT_CORPUS` points at the published corpus; skipped otherwise.

Published corpus: 72 trajectories, 2,787 raw tool calls on the transcript,
2,482 shipped tool calls.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from mbft import corpus

MBFT_CORPUS = os.environ.get("MBFT_CORPUS")

EXPECTED_EPISODES = 72
EXPECTED_RAW_TOOL_CALLS = 2787
EXPECTED_SHIPPED_TOOL_CALLS = 2482


def _shipped_tool_calls(episodes: list[corpus.Episode]) -> int:
    total = 0
    for episode in episodes:
        for message in episode.messages:
            total += len(corpus.tool_calls(message))
    return total


@pytest.mark.skipif(not MBFT_CORPUS, reason="MBFT_CORPUS not set")
def test_corpus_counts() -> None:
    root = Path(str(MBFT_CORPUS))
    episodes = corpus.load_corpus(root)
    assert len(episodes) == EXPECTED_EPISODES
    shipped = _shipped_tool_calls(episodes)
    assert shipped == EXPECTED_SHIPPED_TOOL_CALLS

    counts_file = root / "counts.json"
    if counts_file.is_file():
        counts = json.loads(counts_file.read_text(encoding="utf-8"))
        assert counts.get("episodes", EXPECTED_EPISODES) == EXPECTED_EPISODES
        assert counts.get("sample_tool_calls", shipped) == EXPECTED_SHIPPED_TOOL_CALLS
        assert counts.get("raw_tool_calls", EXPECTED_RAW_TOOL_CALLS) == EXPECTED_RAW_TOOL_CALLS
