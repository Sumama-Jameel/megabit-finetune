"""Leakage audit for a split and a training corpus.

This is a read-only check. It looks for the failures that are cheap to detect
and expensive to discover after a run:

* an episode in both train and eval or val,
* a research-only episode used for training,
* a hidden test patch copied into a training message,
* an evaluation fixture prompt copied into a training message.

It reports every hit with the episode id and the matched text, and it is
allowed to return ``ok: False``. It never edits data.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .corpus import Episode

RESEARCH_LABELS = {"research_only"}


def _messages_text(episode: Episode) -> str:
    parts = []
    for message in episode.messages:
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        for call in message.get("tool_calls") or []:
            parts.append(json.dumps(call, ensure_ascii=False, sort_keys=True))
    return "\n".join(parts)


def _hidden_strings(episode: Episode) -> list[tuple[str, str]]:
    """(label, text) pairs that must never appear in training text."""
    found: list[tuple[str, str]] = []
    metadata = dict(episode.metadata or {})
    for key in ("test_patch", "hidden_tests", "eval_patch"):
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            found.append((key, value.strip()))
    return found


def _fixture_prompts(fixtures: Any) -> list[tuple[str, str]]:
    if fixtures is None:
        return []
    prompts: list[tuple[str, str]] = []
    if isinstance(fixtures, dict):
        for leg, cases in fixtures.items():
            if not isinstance(cases, list):
                continue
            for index, case in enumerate(cases):
                if isinstance(case, dict):
                    prompt = case.get("prompt")
                    if isinstance(prompt, str) and prompt.strip():
                        prompts.append((f"{leg}[{index}]", prompt.strip()))
    elif isinstance(fixtures, Iterable):
        for index, case in enumerate(fixtures):
            if isinstance(case, dict):
                prompt = case.get("prompt")
                if isinstance(prompt, str) and prompt.strip():
                    prompts.append((f"fixture[{index}]", prompt.strip()))
    return prompts


def audit(
    episodes: list[Episode],
    splits: dict[str, Any],
    fixtures: Any = None,
) -> dict[str, Any]:
    problems: list[dict[str, Any]] = []
    by_id = {episode.id: episode for episode in episodes}
    # Real `splits.json` nests ids under `splits`; a bare {train,eval,val} also works.
    nested = splits.get("splits") if isinstance(splits, dict) else None
    source = nested if isinstance(nested, dict) else splits
    train = list(source.get("train") or [])
    for name in ("eval", "val"):
        other = set(source.get(name) or [])
        for episode_id in sorted(set(train) & other):
            problems.append(
                {"kind": "split_overlap", "episode": episode_id, "split": name}
            )

    hidden: list[tuple[str, str, str]] = []
    for episode in episodes:
        for label, text in _hidden_strings(episode):
            hidden.append((episode.id, label, text))
    prompts = _fixture_prompts(fixtures)

    scanned = 0
    hits = 0
    for episode_id in train:
        found = by_id.get(episode_id)
        if found is None:
            problems.append(
                {"kind": "unknown_train_episode", "episode": episode_id}
            )
            continue
        if found.label in RESEARCH_LABELS:
            problems.append(
                {"kind": "research_in_train", "episode": episode_id,
                 "label": found.label}
            )
        text = _messages_text(found)
        scanned += 1
        for hidden_id, label, value in hidden:
            if value and value in text:
                hits += 1
                problems.append(
                    {"kind": "hidden_string_in_train", "episode": episode_id,
                     "source": hidden_id, "field": label}
                )
        for name, prompt in prompts:
            if prompt and prompt in text:
                hits += 1
                problems.append(
                    {"kind": "fixture_prompt_in_train", "episode": episode_id,
                     "fixture": name}
                )

    return {
        "ok": not problems,
        "train_episodes": len(train),
        "episodes_scanned": scanned,
        "hidden_strings_checked": len(hidden),
        "fixture_prompts_checked": len(prompts),
        "hits": hits,
        "problems": problems,
    }


def write(payload: dict[str, Any], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return target
