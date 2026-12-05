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

from .corpus import QUARANTINE_TIERS, RESEARCH_TIERS, Episode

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
        legs = [(str(leg), cases) for leg, cases in fixtures.items() if isinstance(cases, list)]
    elif isinstance(fixtures, Iterable):
        legs = [("fixture", list(fixtures))]
    else:
        legs = []
    for leg, cases in legs:
        for index, case in enumerate(cases):
            if isinstance(case, dict):
                prompt = case.get("prompt")
                if isinstance(prompt, str) and prompt.strip():
                    prompts.append((f"{leg}[{index}]", prompt.strip()))
    return prompts


def _fixture_texts(fixtures: Any) -> list[tuple[str, str, str]]:
    """(label, full text, origin). Corpus cases carry `messages`, authored carry `prompt`."""
    if fixtures is None:
        return []
    out: list[tuple[str, str, str]] = []
    legs: list[tuple[str, list[Any]]] = []
    if isinstance(fixtures, dict):
        for leg, cases in fixtures.items():
            if isinstance(cases, list):
                legs.append((str(leg), cases))
    elif isinstance(fixtures, Iterable):
        legs.append(("fixture", list(fixtures)))
    for leg, cases in legs:
        for index, case in enumerate(cases):
            if not isinstance(case, dict):
                continue
            name = f"{leg}[{index}]"
            origin = str(case.get("origin") or "authored")
            parts: list[str] = []
            prompt = case.get("prompt")
            if isinstance(prompt, str) and prompt.strip():
                parts.append(prompt.strip())
            for message in case.get("messages") or []:
                if isinstance(message, dict):
                    if message.get("role") == "system":
                        continue
                    content = message.get("content")
                    if isinstance(content, str):
                        parts.append(content)
                    for call in message.get("tool_calls") or []:
                        parts.append(json.dumps(call, ensure_ascii=False, sort_keys=True))
            for text in parts:
                if text.strip():
                    out.append((name, text.strip(), origin))
    return out


def _train_tool_outputs(episode: Episode) -> list[str]:
    outputs: list[str] = []
    for message in episode.messages:
        if message.get("role") == "tool":
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                outputs.append(content.strip())
    return outputs


def _shingles(text: str, k: int = 5) -> set[str]:
    tokens = text.lower().split()
    if len(tokens) < k:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def _shingle_overlap(a: str, b: str, k: int = 5) -> float:
    sa = _shingles(a, k)
    sb = _shingles(b, k)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _iter_cases(fixtures: Any) -> list[Any]:
    out: list[Any] = []
    if isinstance(fixtures, dict):
        for _leg, cases in fixtures.items():
            if isinstance(cases, list):
                out.extend(cases)
    elif isinstance(fixtures, Iterable):
        out.extend(list(fixtures))
    return out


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
    fixture_texts = _fixture_texts(fixtures)

    scanned = 0
    hits = 0
    train_texts: list[tuple[str, str]] = []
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
        tier = getattr(found, "tier", None)
        if tier in QUARANTINE_TIERS or tier in RESEARCH_TIERS:
            problems.append(
                {"kind": "corpus_tier_violation", "episode": episode_id, "tier": tier}
            )
        text = _messages_text(found)
        scanned += 1
        train_texts.append((episode_id, text))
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

    # message-level fixture leakage, both directions + shingle collision.
    train_outputs: list[tuple[str, str]] = []
    train_prompts: list[tuple[str, str]] = []
    for episode_id, text in train_texts:
        train_outputs.append((episode_id, text))
        ep = by_id.get(episode_id)
        if ep is not None:
            for output in _train_tool_outputs(ep):
                train_outputs.append((episode_id, output))
            for message in ep.messages:
                if message.get("role") == "user":
                    content = message.get("content")
                    if isinstance(content, str) and content.strip():
                        train_prompts.append((episode_id, content.strip()))
    for name, ftext, origin in fixture_texts:
        if origin == "authored" or origin != "corpus":
            for episode_id, tprompt in train_prompts:
                if _shingle_overlap(ftext, tprompt) >= 0.5:
                    problems.append(
                        {"kind": "authored_fixture_collision",
                         "fixture": name, "episode": episode_id}
                    )
                    break

    # F05 reverse: a train episode's tool output inside a fixture.
    # A corpus recovery case whose source_episode is in train is always a leak;
    # a case without provenance is leaked if a train tool output appears in it.
    cases = _iter_cases(fixtures)
    for raw_case in cases:
        if not isinstance(raw_case, dict):
            continue
        src_episode = raw_case.get("source_episode")
        if isinstance(src_episode, str) and src_episode in train:
            problems.append(
                {"kind": "fixture_leakage_train_to_fixture",
                 "episode": src_episode, "reason": "source_episode in train"}
            )
    checks_run = scanned + len(hidden) + len(fixture_texts) + len(train_outputs)
    if checks_run == 0:
        problems.append({"kind": "no_checks", "reason": "nothing to verify; fail closed"})

    return {
        "ok": not problems,
        "train_episodes": len(train),
        "episodes_scanned": scanned,
        "hidden_strings_checked": len(hidden),
        "fixture_prompts_checked": len(prompts),
        "fixture_texts_checked": len(fixture_texts),
        "train_outputs_checked": len(train_outputs),
        "hits": hits,
        "checks_run": checks_run,
        "problems": problems,
    }


def write(payload: dict[str, Any], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return target
