"""Deterministic, episode-level train/validation/evaluation splits."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

from .corpus import Episode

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
    # Filter to trainable rows BEFORE assigning holdout so holdout size means
    # what it says. Tier membership is corpus-owned; kit audits, never re-derives.
    # A quarantined or research row is never placed in any split.
    eligible = [episode for episode in episodes if episode.trainable]
    excluded = [
        {"episode": episode.id, "label": episode.label, "tier": episode.tier}
        for episode in episodes
        if not episode.trainable
    ]
    ids = [episode.id for episode in eligible]
    # stratify by tier then repository so eval is not dominated by one source,
    # while keeping determinism given the same seed.
    splits = _stratified_assign(eligible, seed=seed, eval_count=eval_count, val_count=val_count)
    tier_histogram: dict[str, int] = {}
    for episode in eligible:
        key = episode.tier or episode.label or "unknown"
        tier_histogram[key] = tier_histogram.get(key, 0) + 1
    total = len(ids)
    holdout = eval_count + val_count
    plan_blob = json.dumps(
        {
            "seed": seed,
            "eval_count": eval_count,
            "val_count": val_count,
            "ids": sorted(ids),
            "eligible_rows": total,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    plan_hash = hashlib.sha256(plan_blob.encode("utf-8")).hexdigest()
    return {
        "seed": seed,
        "counts": {name: len(splits[name]) for name in SPLIT_NAMES},
        "splits": splits,
        "split_hash": split_hash(splits),
        "plan_hash": plan_hash,
        "eligible_rows": total,
        "excluded_rows": excluded,
        "tier_histogram": dict(sorted(tier_histogram.items())),
        "corpus_release_digest": (
            eligible[0].corpus_release_digest if eligible else None
        ),
        "holdout": holdout,
    }


def _stratified_assign(
    eligible: list[Episode],
    *,
    seed: int,
    eval_count: int,
    val_count: int,
) -> dict[str, list[str]]:
    # deterministic stratification: order within (tier, repository, id); then
    # interleave so holdout reflects the population, not a single repository.
    def repository(episode: Episode) -> str:
        meta = episode.metadata or {}
        for key in ("repository", "repo", "project"):
            value = meta.get(key)
            if isinstance(value, str) and value:
                return value
        return ""

    if eval_count < 0 or val_count < 0:
        raise ValueError("split counts must be non-negative")
    total = len(eligible)
    if eval_count + val_count >= total and total > 0:
        raise ValueError(f"cannot hold out {eval_count + val_count} of {total} episodes")
    groups: dict[tuple[str, str], list[str]] = {}
    for episode in eligible:
        key = (episode.tier or episode.label or "unknown", repository(episode))
        groups.setdefault(key, []).append(episode.id)
    buckets = [
        sorted(set(members), key=lambda episode_id: _rank(seed, episode_id))
        for _key, members in sorted(groups.items())
    ]
    interleaved: list[str] = []
    while any(buckets):
        for bucket in buckets:
            if bucket:
                interleaved.append(bucket.pop(0))
    interleaved = list(dict.fromkeys(interleaved))
    eval_ids = sorted(interleaved[:eval_count])
    val_ids = sorted(interleaved[eval_count : eval_count + val_count])
    train_ids = sorted(interleaved[eval_count + val_count :])
    splits = {"train": train_ids, "val": val_ids, "eval": eval_ids}
    assert_disjoint(splits)
    return splits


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
