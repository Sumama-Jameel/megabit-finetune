#!/usr/bin/env python3
"""Fail on stale documented numbers drift (offline). No personal paths/secrets."""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# stale numbers the remediation removed; allowed only in CHANGELOG.md
STALE = [
    r"\b123 passed\b",
    r"\b20 briefing", r"\b20 briefing ineligible\b",
    r"\b5 schema invalid\b", r"\b5 schema-invalid\b",
    r"\b66 rows\b", r"\b66 episodes\b", r"\b66-episode\b",
    r"\bcorpus-66\.zip\b",
    r"/home/sumama/",
    r"/home/[A-Za-z0-9_.-]+/",
]
SCAN_SUFFIXES = {".md", ".txt", ".yaml", ".yml"}
SKIP_PARTS = {".git", ".github", "build", "dist", "Finetuning-results", "fixtures", ".venv"}


def main() -> int:
    problems: list[str] = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or path.suffix not in SCAN_SUFFIXES:
            continue
        if any(part in SKIP_PARTS for part in path.parts):
            continue
        if path.name in {"CHANGELOG.md", "REMEDIATION_PLAN_FINETUNE.md", "REMAINING_WORK.txt"}:
            continue
        rel = str(path.relative_to(ROOT))
        text = path.read_text(encoding="utf-8", errors="replace")
        for pattern in STALE:
            for match in re.finditer(pattern, text):
                problems.append(f"{rel}: stale {match.group(0)!r}")
    if problems:
        print("\n".join(problems))
        return 1
    print("docs drift check: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
