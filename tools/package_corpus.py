#!/usr/bin/env python3
"""Package the 66 legacy trajectory episodes and all their evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = Path("/home/sumama/Private") / ("megabit" + "-trajectories")
EXPECTED_EPISODES = 66
TOP_LEVEL_FILES = (
    "release_manifest.json",
    "verify.py",
    "README.md",
    "LICENSE",
    "DATA_CARD.md",
    "THIRD_PARTY_NOTICES.md",
    "counts.json",
)
REPO_FILES = ("sft_exclusions.json",)


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build(source: str | Path, out: str | Path, hash_out: str | Path) -> dict:
    root = Path(source)
    target = Path(out)
    hash_path = Path(hash_out)
    if not (root / "episodes").is_dir():
        raise SystemExit(f"no episodes directory under {root}")
    manifest_path = root / "training_manifest.json"
    if not manifest_path.is_file():
        raise SystemExit(f"missing training manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get("episodes") or []
    if not isinstance(entries, list):
        raise SystemExit("training manifest episodes must be a list")
    by_id = {
        str(entry.get("episode")): entry
        for entry in entries
        if isinstance(entry, dict) and entry.get("episode")
    }
    legacy_ids = sorted(
        path.parent.parent.name
        for path in (root / "episodes").glob("*/evidence/briefing_policy.json")
    )
    if len(legacy_ids) != EXPECTED_EPISODES:
        raise SystemExit(
            f"expected {EXPECTED_EPISODES} legacy episodes, found {len(legacy_ids)}"
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(target, "w", ZIP_DEFLATED, compresslevel=6) as archive:
        for episode_id in legacy_ids:
            episode_dir = root / "episodes" / episode_id
            sample = episode_dir / f"{episode_id}.sample.jsonl"
            if not sample.is_file():
                raise SystemExit(f"sample row missing: {sample}")
            entry = by_id.get(episode_id)
            if not isinstance(entry, dict):
                raise SystemExit(f"episode missing from manifest: {episode_id}")
            manifest_file = root / str(entry.get("path") or "")
            if not manifest_file.is_file():
                raise SystemExit(f"manifest sample missing: {manifest_file}")
            if sha256(manifest_file) != entry.get("sha256"):
                raise SystemExit(f"sample hash mismatch: {episode_id}")
            for path in sorted(episode_dir.rglob("*")):
                if path.is_file():
                    relative = path.relative_to(episode_dir)
                    archive.write(path, f"corpus/episodes/{episode_id}/{relative}")
        legacy_set = set(legacy_ids)
        legacy_manifest = dict(manifest)
        legacy_manifest["episodes"] = [
            entry
            for entry in entries
            if isinstance(entry, dict) and str(entry.get("episode")) in legacy_set
        ]
        archive.writestr(
            "corpus/training_manifest.json",
            json.dumps(legacy_manifest, indent=2, sort_keys=True) + "\n",
        )
        for name in TOP_LEVEL_FILES:
            path = root / name
            if path.is_file():
                archive.write(path, f"corpus/{name}")
        for name in REPO_FILES:
            path = ROOT / name
            if path.is_file():
                archive.write(path, f"corpus/{name}")

    payload = {
        "zip": target.name,
        "sha256": sha256(target),
        "bytes": target.stat().st_size,
        "sample_rows": EXPECTED_EPISODES,
        "episode_rows": EXPECTED_EPISODES,
        "evidence_rows": EXPECTED_EPISODES,
    }
    hash_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=str(DEFAULT_SOURCE))
    parser.add_argument("--out", default=str(ROOT / "corpus-66.zip"))
    parser.add_argument("--hash-out", default=str(ROOT / "CORPUS_ZIP_SHA256.txt"))
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.out, args.hash_out), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
