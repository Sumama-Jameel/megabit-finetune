"""Supervised fine-tuning data pipeline.

Curated assistant action and final-answer targets. Loss is masked to
assistant turns only. Tool-use and no-tool examples are labelled separately.
Planning and reasoning annotations are included only when genuinely captured
by the source data; this builder never synthesizes them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from typing import Protocol as TypingProtocol

from .corpus import SFT_LABELS, Episode, assistant_turns, is_no_tool, is_tool_use
from .data_annotations import for_turn
from .protocol import Protocol, assistant_spans
from .validate import validate_episode


class TextRenderer(TypingProtocol):
    def render_text(
        self, messages: list[dict], tools: list[dict] | None = None
    ) -> str: ...

    def tokenize_with_offsets(
        self, text: str
    ) -> tuple[list[int], list[tuple[int, int]]]: ...


def _classify(
    ep: Episode, index: int, message: dict, total_assistant: int
) -> str:
    if is_tool_use(message):
        return "tool_use"
    is_last = index == total_assistant - 1
    if is_last and ep.metadata.get("ends_with_final_answer") is True:
        return "final_answer"
    if is_no_tool(message):
        return "no_tool"
    return "empty"


def build(
    episodes: list[Episode],
    protocol: Protocol,
    renderer: TextRenderer,
    out_dir: str | Path,
    annotations: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    skipped: list[dict] = []
    kind_counts: dict[str, int] = {}
    plan_annotations = 0
    total_context_tokens = 0
    kept_context_tokens = 0
    target_tokens = 0
    dropped_context = 0
    episodes_used: list[str] = []

    for ep in episodes:
        # corpus-owned tier first; legacy label fallback. tier membership is
        # never re-derived here and a quarantined row can never enter SFT.
        if ep.tier is not None:
            if not ep.sft_trainable:
                skipped.append(
                    {"episode": ep.id, "reason": f"tier:{ep.tier}"}
                )
                continue
        elif ep.label not in SFT_LABELS:
            skipped.append(
                {"episode": ep.id, "reason": f"label:{ep.label}"}
            )
            continue
        elif ep.briefing_ineligible:
            skipped.append(
                {"episode": ep.id, "reason": "briefing_ineligible"}
            )
            continue

        check = validate_episode(ep)
        if not check["ok"]:
            skipped.append(
                {
                    "episode": ep.id,
                    "reason": "schema_invalid",
                    "problems": check["problems"][:5],
                }
            )
            continue

        text = renderer.render_text(ep.messages, ep.tools)
        ids, offsets = renderer.tokenize_with_offsets(text)
        spans = assistant_spans(
            text, protocol.assistant_start, protocol.turn_end
        )
        turns = list(assistant_turns(ep.messages))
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

        episodes_used.append(ep.id)
        total_assistant = len(turns)

        for turn_index, (msg_pos, message) in enumerate(turns):
            cs, ce = spans[turn_index]
            target_idx = [
                i
                for i, (s, e) in enumerate(offsets)
                if s >= cs and e <= ce and e > s
            ]
            if not target_idx:
                skipped.append(
                    {
                        "episode": ep.id,
                        "turn": turn_index,
                        "reason": "empty_target",
                    }
                )
                continue
            a, b = target_idx[0], target_idx[-1] + 1
            prefix = ids[:a]
            target = ids[a:b]
            if not target:
                skipped.append(
                    {"episode": ep.id, "turn": turn_index, "reason": "zero_target"}
                )
                continue
            if len(target) > protocol.max_len:
                skipped.append(
                    {"episode": ep.id, "turn": turn_index, "reason": "target_too_long"}
                )
                continue

            budget = protocol.max_len - len(target)
            kept_prefix = prefix
            dropped = 0
            if len(prefix) > budget:
                head = max(min(protocol.crop_head, budget), 0)
                tail = max(budget - head, 0)
                kept_prefix = (
                    prefix[:head] + (prefix[-tail:] if tail else [])
                ) if budget else []
                dropped = len(prefix) - len(kept_prefix)

            input_ids = kept_prefix + target
            labels = [-100] * len(kept_prefix) + list(target)
            if len(input_ids) != len(labels) or len(input_ids) > protocol.max_len:
                skipped.append(
                    {"episode": ep.id, "turn": turn_index, "reason": "length_invariant"}
                )
                continue

            kind = _classify(ep, turn_index, message, total_assistant)
            kind_counts[kind] = kind_counts.get(kind, 0) + 1

            annotation = (
                for_turn(annotations or {}, ep.id, turn_index)
                if annotations is not None
                else None
            )
            has_plan = annotation is not None
            if has_plan:
                plan_annotations += 1

            total_context_tokens += len(prefix)
            kept_context_tokens += len(kept_prefix)
            dropped_context += dropped
            target_tokens += len(target)

            rows.append(
                {
                    "id": f"{ep.id}:t{turn_index}",
                    "source_episode": ep.id,
                    "message_index": msg_pos,
                    "kind": kind,
                    "input_ids": input_ids,
                    "labels": labels,
                    "context_tokens": len(prefix),
                    "kept_context_tokens": len(kept_prefix),
                    "target_tokens": len(target),
                    "dropped_context_tokens": dropped,
                    "has_plan_annotation": has_plan,
                    "plan_annotation": (
                        annotation.get("plan") if annotation else None
                    ),
                    "tool_selection_annotation": (
                        annotation.get("tool_selection") if annotation else None
                    ),
                }
            )

    train_path = out / "train.jsonl"
    with train_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    total_context = total_context_tokens or 1
    manifest = {
        "pipeline": "sft",
        "protocol_hash": protocol.hash(),
        "rows": len(rows),
        "episodes_used": episodes_used,
        "episodes_skipped": skipped,
        "kind_counts": kind_counts,
        "tool_use_rows": kind_counts.get("tool_use", 0),
        "no_tool_rows": kind_counts.get("no_tool", 0),
        "final_answer_rows": kind_counts.get("final_answer", 0),
        "plan_annotations": plan_annotations,
        "tool_selection_annotations": sum(
            1
            for row in rows
            if row.get("tool_selection_annotation") is not None
        ),
        "invented_annotations": 0,
        "reasoning_available_source": sum(
            1 for ep in episodes_used
            if any(
                ep_.id == ep and ep_.metadata.get("reasoning_available")
                for ep_ in episodes
            )
        ),
        "total_context_tokens": total_context_tokens,
        "kept_context_tokens": kept_context_tokens,
        "dropped_context_tokens": dropped_context,
        "context_coverage": round(kept_context_tokens / total_context, 6),
        "target_tokens": target_tokens,
        "max_len": protocol.max_len,
        "train_file": train_path.name,
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=1) + "\n", encoding="utf-8"
    )
    return manifest
