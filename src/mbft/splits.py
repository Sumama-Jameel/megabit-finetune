"""Deterministic, episode-level train/validation/evaluation splits."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

from .corpus import EXCLUDED_LABELS, Episode

SPLIT_NAMES = ("train", "val", "eval")


def _rank(seed: int, episode_id: str) -> str:
    return hashlib.sha256(f"{seed}:{episode_id}".encode()).hexdigest()


def assign(
    episode_ids: Iterable[str],
    *,
    seed: int,
    eval_count: int,
    val_count: int,
) -> dict[str, list[str]]:
    ids = sorted(set(episode_ids))
    if eval_count < 0 or val_count < 0:
        raise ValueError("split counts must be non-negative")
    if eval_count + val_count >= len(ids):
        raise ValueError(
            f"cannot hold out {eval_count + val_count} of {len(ids)} episodes"
        )
    ranked = sorted(ids, key=lambda episode_id: _rank(seed, episode_id))
    eval_ids = sorted(ranked[:eval_count])
    val_ids = sorted(ranked[eval_count : eval_count + val_count])
    train_ids = sorted(ranked[eval_count + val_count :])
    splits = {"train": train_ids, "val": val_ids, "eval": eval_ids}
    assert_disjoint(splits)
    return splits


def assert_disjoint(splits: dict[str, list[str]]) -> None:
    seen: dict[str, str] = {}
    for name in SPLIT_NAMES:
        for episode_id in splits.get(name, []):
            if episode_id in seen:
                raise ValueError(
                    f"episode {episode_id} is in both {seen[episode_id]} and {name}"
                )
            seen[episode_id] = name


def split_hash(splits: dict[str, list[str]]) -> str:
    payload = {name: sorted(splits.get(name, [])) for name in SPLIT_NAMES}
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def build(
    episodes: list[Episode],
    *,
    seed: int,
    eval_count: int,
    val_count: int,
) -> dict[str, object]:
    # research_only episodes may be read but are never placed in any split;
    # corpus.EXCLUDED_LABELS. The leakage audit still fails closed if one
    # ever ends up in train.
    eligible = [episode for episode in episodes if episode.label not in EXCLUDED_LABELS]
    ids = [episode.id for episode in eligible]
    splits = assign(ids, seed=seed, eval_count=eval_count, val_count=val_count)
    return {
        "seed": seed,
        "counts": {name: len(splits[name]) for name in SPLIT_NAMES},
        "splits": splits,
        "split_hash": split_hash(splits),
    }


def write(path: str | Path, payload: dict[str, object]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def load(path: str | Path) -> dict[str, object]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: root must be an object")
    splits = payload.get("splits")
    if not isinstance(splits, dict):
        raise ValueError(f"{path}: missing splits")
    clean = {name: list(splits.get(name, [])) for name in SPLIT_NAMES}
    assert_disjoint(clean)
    declared = payload.get("split_hash")
    if not isinstance(declared, str) or declared != split_hash(clean):
        raise ValueError(f"{path}: split hash does not match contents")
    return payload


def episodes_for(
    episodes: list[Episode], payload: dict[str, object], name: str
) -> list[Episode]:
    splits = payload.get("splits")
    if not isinstance(splits, dict):
        return []
    wanted = set(splits.get(name) or [])
    return [episode for episode in episodes if episode.id in wanted]
