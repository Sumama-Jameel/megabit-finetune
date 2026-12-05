#!/usr/bin/env python3
"""Package a corpus release read-only under the tiered contract.

Reads ``catalog.json`` (no retired ``training_manifest.json``), verifies every
sample sha256, never modifies the source, and emits a versioned bundle. The
source is taken from ``--source`` or the ``MBFT_CORPUS`` env var; no personal
path is hardcoded. Pure stdlib.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_EPISODES = 72
CATALOG_KIND = "megabit.dataset.catalog"
TOP_LEVEL_FILES = (
    "release_manifest.json",
    "verify.py",
    "README.md",
    "LICENSE",
    "DATA_CARD.md",
    "THIRD_PARTY_NOTICES.md",
    "counts.json",
    "catalog.json",
)
REPO_FILES = ("sft_exclusions.json",)
RETIRED_FILES = ("training_manifest.json",)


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
    catalog_path = root / "catalog.json"
    if not catalog_path.is_file():
        raise SystemExit(f"missing catalog.json under {root} (tiered contract required)")
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    if not isinstance(catalog, dict):
        raise SystemExit("catalog.json must be an object")
    if catalog.get("kind") is not None and catalog.get("kind") != CATALOG_KIND:
        raise SystemExit(f"unsupported catalog kind {catalog.get('kind')!r}; supported {CATALOG_KIND}")
    episodes = catalog.get("episodes") or []
    if not isinstance(episodes, list):
        raise SystemExit("catalog episodes must be a list")
    if len(episodes) != EXPECTED_EPISODES:
        raise SystemExit(f"expected {EXPECTED_EPISODES} episodes, found {len(episodes)}")

    ids = sorted(str(e.get("task_id")) for e in episodes if isinstance(e, dict) and e.get("task_id"))
    if len(ids) != len(set(ids)) or len(ids) != EXPECTED_EPISODES:
        raise SystemExit("catalog task_id set is not 72 unique ids")

    target.parent.mkdir(parents=True, exist_ok=True)
    file_count = 0
    with ZipFile(target, "w", ZIP_DEFLATED, compresslevel=6) as archive:
        for entry in sorted(episodes, key=lambda e: str(e.get("task_id"))):
            if not isinstance(entry, dict):
                raise SystemExit("catalog episode entry must be an object")
            task_id = str(entry.get("task_id"))
            rel_path = str(entry.get("path") or "")
            sample = root / rel_path
            if not sample.is_file():
                raise SystemExit(f"sample row missing: {sample}")
            expected_sha = entry.get("sha256")
            if isinstance(expected_sha, str) and expected_sha and sha256(sample) != expected_sha:
                raise SystemExit(f"sample hash mismatch: {task_id}")
            episode_dir = sample.parent
            for path in sorted(episode_dir.rglob("*")):
                if path.is_file():
                    relative = path.relative_to(episode_dir)
                    archive.write(path, f"corpus/episodes/{task_id}/{relative}")
                    file_count += 1
        for name in TOP_LEVEL_FILES:
            path = root / name
            if path.is_file():
                archive.write(path, f"corpus/{name}")
                file_count += 1
        for name in REPO_FILES:
            path = ROOT / name
            if path.is_file():
                archive.write(path, f"corpus/{name}")
                file_count += 1

    payload = {
        "zip": target.name,
        "sha256": sha256(target),
        "bytes": target.stat().st_size,
        "contract_version": "v4",
        "catalog_kind": CATALOG_KIND,
        "release_digest": catalog.get("sha256") or _release_digest(root),
        "sample_rows": EXPECTED_EPISODES,
        "episode_rows": EXPECTED_EPISODES,
        "file_count": file_count,
        "retired_files": list(RETIRED_FILES),
    }
    hash_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def _release_digest(root: Path) -> str | None:
    manifest = root / "release_manifest.json"
    if manifest.is_file():
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            for key in ("sha256", "digest", "release_digest", "tree_sha256"):
                if isinstance(data.get(key), str):
                    return data[key]
        except (OSError, json.JSONDecodeError):
            return None
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=os.environ.get("MBFT_CORPUS", ""))
    parser.add_argument("--out", default=str(ROOT / "dist" / "corpus-v4.zip"))
    parser.add_argument("--hash-out", default=str(ROOT / "CORPUS_ZIP_SHA256.txt"))
    args = parser.parse_args()
    if not args.source:
        raise SystemExit("no corpus source; pass --source or set MBFT_CORPUS")
    print(json.dumps(build(args.source, args.out, args.hash_out), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
