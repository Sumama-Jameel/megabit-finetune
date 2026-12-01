"""Continued pretraining data pipeline.

Complete ordered transcripts. Every token is supervised. Tool results,
failures, and retries are preserved exactly as recorded. Truncation and token
coverage are measured and reported, never hidden.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from typing import Protocol as TypingProtocol

from .corpus import EXCLUDED_LABELS, OPTIONAL_LABELS, TRAINABLE_LABELS, Episode
from .protocol import Protocol, crop_ids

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
    def render_ids(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        add_generation_prompt: bool = False,
    ) -> list[int]: ...

    @property
    def eos_id(self) -> int | None: ...


def eligible(episodes: list[Episode]) -> tuple[list[Episode], list[dict]]:
    """Split episodes into trainable and excluded-with-reason."""
    kept: list[Episode] = []
    excluded: list[dict] = []
    for ep in episodes:
        if ep.briefing_ineligible:
            excluded.append(
                {"episode": ep.id, "label": ep.label, "reason": "briefing_ineligible"}
            )
        elif ep.label in TRAINABLE_LABELS or ep.label in OPTIONAL_LABELS:
            kept.append(ep)
        elif ep.label in EXCLUDED_LABELS:
            excluded.append({"episode": ep.id, "label": ep.label, "reason": ep.label})
        else:
            excluded.append(
                {"episode": ep.id, "label": ep.label, "reason": "unknown_label"}
            )
    return kept, excluded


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
    excluded: list[dict] = []
    optional_rows: list[dict] = []

    for ep in episodes:
        if ep.briefing_ineligible:
            excluded.append(
                {"episode": ep.id, "label": ep.label, "reason": "briefing_ineligible"}
            )
            continue
        if ep.label not in TRAINABLE_LABELS and ep.label not in OPTIONAL_LABELS:
            excluded.append(
                {"episode": ep.id, "label": ep.label, "reason": ep.label}
            )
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

        ids = renderer.render_ids(ep.messages, ep.tools, add_generation_prompt=False)
        source_len = len(ids)
        cropped, dropped = crop_ids(
            ids, protocol.max_len, protocol.crop_head, protocol.crop_tail
        )
        eos = renderer.eos_id
        added = 0
        if eos is not None and (not cropped or cropped[-1] != eos):
            if len(cropped) < protocol.max_len:
                cropped = cropped + [eos]
            else:
                cropped = cropped[:-1] + [eos]
                dropped += 1
            added = 1

        kept_source = len(cropped) - added
        total_tokens += source_len
        kept_tokens += kept_source
        synthetic_tokens += added
        dropped_tokens += dropped
        if dropped:
            truncated_count += 1

        rows.append(
            {
                "id": ep.id,
                "source_episode": ep.id,
                "input_ids": cropped,
                "labels": list(cropped),
                "source_tokens": source_len,
                "kept_tokens": len(cropped),
                "kept_source_tokens": kept_source,
                "synthetic_tokens": added,
                "dropped_tokens": dropped,
                "truncated": dropped > 0,
                "label": ep.label,
                **({optional["flag"]: True} if optional else {}),
            }
        )
        episodes_report.append(
            {
                "episode": ep.id,
                "label": ep.label,
                "source_tokens": source_len,
                "kept_tokens": len(cropped),
                "kept_source_tokens": kept_source,
                "synthetic_tokens": added,
                "dropped_tokens": dropped,
                "truncated": dropped > 0,
            }
        )

    train_path = out / "train.jsonl"
    with train_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    coverage = round(kept_tokens / total_tokens, 6) if total_tokens else 0.0
    manifest = {
        "pipeline": "cpt",
        "protocol_hash": protocol.hash(),
        "rows": len(rows),
        "episodes_in": len(episodes),
        "episodes_excluded": excluded,
        "optional_rows": optional_rows,
        "total_source_tokens": total_tokens,
        "kept_tokens": kept_tokens + synthetic_tokens,
        "kept_source_tokens": kept_tokens,
        "synthetic_tokens": synthetic_tokens,
        "dropped_tokens": dropped_tokens,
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
