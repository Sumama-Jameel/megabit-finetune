"""Continued training data pipeline, assistant-only loss.

Complete ordered transcripts are preserved, but the loss is masked to the
assistant turns. The system prompt, the tool catalog, user turns and tool
results are context, not targets: supervising them taught the model to write
system prompts instead of doing the work.

Long transcripts are packed by whole turns, not cropped at a fixed head and
tail. The system block is always kept and the most recent turns are kept until
the budget is reached. A turn is never split, and an assistant call turn is
never separated from its tool results. Every drop is counted and reported.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from typing import Protocol as TypingProtocol

from .corpus import (
    EXCLUDED_LABELS,
    QUARANTINE_TIERS,
    TRAINABLE_LABELS,
    Episode,
    assistant_turns,
)
from .protocol import Protocol, assistant_spans

OPTIONAL_NOTES = {
    "network_dependent": {
        "flag": "network_for_tests",
        "note": "Internet is used only by its test command; no model or episode run.",
        "opt_out": "Remove rows with network_for_tests=true.",
    },
    "quarantine_test_only": {
        "flag": "non_coding_action",
        "note": "Not a coding task, but it has real tool calls and events.",
        "opt_out": "Remove rows with non_coding_action=true.",
    },
}


class Renderer(TypingProtocol):
    def render_text(self, messages: list[dict], tools: list[dict] | None = None) -> str: ...

    def tokenize_with_offsets(
        self, text: str
    ) -> tuple[list[int], list[tuple[int, int]]]: ...

    @property
    def eos_id(self) -> int | None: ...


def not_trainable_reason(ep: Episode) -> str | None:
    """Corpus-owned tier first; legacy label fallback. None means trainable."""
    if ep.tier is not None:
        if ep.tier in QUARANTINE_TIERS:
            return "quarantine"
        if ep.tier == "research":
            return "research"
        if ep.eligible_train is not True:
            return ep.tier or "not_eligible"
        return None
    if ep.briefing_ineligible:
        return "briefing_ineligible"
    if ep.label in EXCLUDED_LABELS or ep.label in QUARANTINE_TIERS:
        return ep.label
    if ep.label not in TRAINABLE_LABELS:
        return "unknown_label"
    return None


def eligible(episodes: list[Episode]) -> tuple[list[Episode], list[dict]]:
    """Split episodes into trainable and excluded-with-reason."""
    kept: list[Episode] = []
    excluded: list[dict] = []
    for ep in episodes:
        reason = not_trainable_reason(ep)
        if reason is None:
            kept.append(ep)
        else:
            excluded.append({"episode": ep.id, "label": ep.label, "reason": reason})
    return kept, excluded


def _token_start(offsets: list[tuple[int, int]], char_pos: int) -> int:
    """First token whose span starts at or after ``char_pos``."""
    for index, (start, end) in enumerate(offsets):
        if start >= char_pos and end > start:
            return index
    return len(offsets)


def _token_end(offsets: list[tuple[int, int]], char_pos: int) -> int:
    """One past the last token whose span ends at or before ``char_pos``."""
    end = 0
    for index, (_start, span_end) in enumerate(offsets):
        if span_end <= char_pos:
            end = index + 1
        else:
            break
    return end


def _message_bounds(
    text: str,
    offsets: list[tuple[int, int]],
    turn_end: str,
    message_count: int,
) -> list[tuple[int, int]] | None:
    """Token range of every message, or ``None`` when the render disagrees.

    Each message closes with the protocol's turn end marker, so the k-th
    marker is the end of the k-th message. A mismatch is a fail-closed skip,
    never a guessed boundary.
    """
    char_ends: list[int] = []
    position = 0
    for _ in range(message_count):
        found = text.find(turn_end, position)
        if found < 0:
            return None
        position = found + len(turn_end)
        char_ends.append(position)
    char_starts = [0] + char_ends[:-1]
    return [
        (_token_start(offsets, start), _token_end(offsets, end))
        for start, end in zip(char_starts, char_ends, strict=True)
    ]


def _assistant_label_mask(
    ids: list[int],
    offsets: list[tuple[int, int]],
    spans: list[tuple[int, int]],
) -> list[int]:
    """``ids`` inside assistant spans, ``-100`` everywhere else."""
    labels = [-100] * len(ids)
    for char_start, char_end in spans:
        for index, (start, end) in enumerate(offsets):
            if start >= char_start and end <= char_end and end > start:
                labels[index] = ids[index]
    return labels


def build(
    episodes: list[Episode],
    protocol: Protocol,
    renderer: Renderer,
    out_dir: str | Path,
) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    episodes_report: list[dict] = []
    total_tokens = 0
    kept_tokens = 0
    synthetic_tokens = 0
    dropped_tokens = 0
    truncated_count = 0
    supervised_total = 0
    masked_total = 0
    turns_dropped_total = 0
    excluded: list[dict] = []
    optional_rows: list[dict] = []
    skipped: list[dict] = []

    for ep in episodes:
        reason = not_trainable_reason(ep)
        if reason is not None:
            excluded.append({"episode": ep.id, "label": ep.label, "reason": reason})
            continue

        optional = OPTIONAL_NOTES.get(ep.label)
        if optional:
            optional_rows.append(
                {
                    "episode": ep.id,
                    "label": ep.label,
                    "flag": optional["flag"],
                    "note": optional["note"],
                    "opt_out": optional["opt_out"],
                }
            )

        text = renderer.render_text(ep.messages, ep.tools)
        ids, offsets = renderer.tokenize_with_offsets(text)
        spans = assistant_spans(text, protocol.assistant_start, protocol.turn_end)
        turns = list(assistant_turns(ep.messages))
        if not turns:
            skipped.append({"episode": ep.id, "reason": "no_assistant_turn"})
            continue
        if len(spans) != len(turns):
            skipped.append(
                {
                    "episode": ep.id,
                    "reason": "span_mismatch",
                    "spans": len(spans),
                    "turns": len(turns),
                }
            )
            continue
        bounds = _message_bounds(text, offsets, protocol.turn_end, len(ep.messages))
        if bounds is None or len(bounds) != len(ep.messages):
            skipped.append({"episode": ep.id, "reason": "turn_boundary_mismatch"})
            continue

        labels = _assistant_label_mask(ids, offsets, spans)
        if all(label == -100 for label in labels):
            skipped.append({"episode": ep.id, "reason": "empty_target"})
            continue

        eos = renderer.eos_id
        reserve = 1 if eos is not None else 0
        budget = protocol.max_len - reserve
        if budget <= 0:
            skipped.append({"episode": ep.id, "reason": "max_len_too_small"})
            continue

        has_system = bool(ep.messages) and ep.messages[0].get("role") == "system"
        start_message = 1 if has_system else 0
        head_end = bounds[0][1] if has_system else 0
        if head_end > budget:
            skipped.append(
                {"episode": ep.id, "reason": "system_too_long",
                 "system_tokens": head_end}
            )
            continue

        turns_dropped = 0
        dropped_turns: list[int] = []
        if len(ids) <= budget:
            dropped = 0
            kept_ids = list(ids)
            kept_labels = list(labels)
        else:
            chosen = None
            for candidate in range(start_message, len(bounds)):
                length = head_end + (bounds[-1][1] - bounds[candidate][0])
                if length <= budget:
                    chosen = candidate
                    break
            if chosen is None:
                skipped.append({"episode": ep.id, "reason": "turn_too_long"})
                continue
            # Keep a structurally valid suffix: it must start at a user turn.
            while chosen < len(bounds) and ep.messages[chosen].get("role") != "user":
                chosen += 1
            if chosen >= len(bounds):
                skipped.append({"episode": ep.id, "reason": "no_user_turn_fits"})
                continue
            dropped = (bounds[chosen][0] - head_end) + max(
                0, len(ids) - bounds[-1][1]
            )
            kept_ids = list(ids[:head_end]) + list(ids[bounds[chosen][0]:])
            kept_labels = list(labels[:head_end]) + list(labels[bounds[chosen][0]:])
            turns_dropped = max(0, chosen - start_message)
            dropped_turns = list(range(start_message, chosen))

        source_len = len(ids)
        eos_added = 0
        if eos is not None:
            if len(kept_ids) >= protocol.max_len:
                kept_ids = kept_ids[:-1]
                kept_labels = kept_labels[:-1]
                dropped += 1
            kept_ids.append(eos)
            kept_labels.append(eos)
            eos_added = 1

        kept_source = len(kept_ids) - eos_added
        supervised = sum(1 for label in kept_labels if label != -100)
        masked = len(kept_labels) - supervised

        total_tokens += source_len
        kept_tokens += kept_source
        synthetic_tokens += eos_added
        dropped_tokens += dropped
        supervised_total += supervised
        masked_total += masked
        turns_dropped_total += turns_dropped
        if dropped or turns_dropped:
            truncated_count += 1

        rows.append(
            {
                "id": ep.id,
                "source_episode": ep.id,
                "input_ids": kept_ids,
                "labels": kept_labels,
                "source_tokens": source_len,
                "kept_tokens": len(kept_ids),
                "kept_source_tokens": kept_source,
                "synthetic_tokens": eos_added,
                "dropped_tokens": dropped,
                "supervised_tokens": supervised,
                "masked_tokens": masked,
                "turns_dropped": turns_dropped,
                "dropped_turns": dropped_turns,
                "truncated": bool(dropped or turns_dropped),
                "label": ep.label,
                **({optional["flag"]: True} if optional else {}),
            }
        )
        episodes_report.append(
            {
                "episode": ep.id,
                "label": ep.label,
                "source_tokens": source_len,
                "kept_tokens": len(kept_ids),
                "kept_source_tokens": kept_source,
                "synthetic_tokens": eos_added,
                "dropped_tokens": dropped,
                "supervised_tokens": supervised,
                "masked_tokens": masked,
                "dropped_turns": dropped_turns,
                "turns_dropped": turns_dropped,
                "truncated": bool(dropped or turns_dropped),
            }
        )

    train_path = out / "train.jsonl"
    with train_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    coverage = round(kept_tokens / total_tokens, 6) if total_tokens else 0.0
    supervised_ratio = (
        round(supervised_total / kept_tokens, 6) if kept_tokens else 0.0
    )
    manifest = {
        "pipeline": "cpt",
        "loss": "assistant_only",
        "protocol_hash": protocol.hash(),
        "rows": len(rows),
        "episodes_in": len(episodes),
        "episodes_excluded": excluded,
        "episodes_skipped": skipped,
        "optional_rows": optional_rows,
        "total_source_tokens": total_tokens,
        "kept_tokens": kept_tokens + synthetic_tokens,
        "kept_source_tokens": kept_tokens,
        "synthetic_tokens": synthetic_tokens,
        "dropped_tokens": dropped_tokens,
        "supervised_tokens": supervised_total,
        "masked_tokens": masked_total,
        "supervised_ratio": supervised_ratio,
        "turns_dropped": turns_dropped_total,
        "coverage": coverage,
        "truncated_rows": truncated_count,
        "max_len": protocol.max_len,
        "crop_head": protocol.crop_head,
        "crop_tail": protocol.crop_tail,
        "per_episode": episodes_report,
        "train_file": train_path.name,
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=1) + "\n", encoding="utf-8"
    )
    return manifest
