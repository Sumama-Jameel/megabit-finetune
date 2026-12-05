"""The repository must not contain references to prior work or external data.

This is a mechanical gate, not a convention. Any future edit that reintroduces
a forbidden reference fails the suite.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

BANNED = [
    re.compile(r"MegaBitFT"),
    re.compile(r"megabit-trajectories"),
    re.compile(r"megabit_sweep"),
    re.compile(r"SCORECARD|scorecard"),
    re.compile(r"preregistration", re.I),
    re.compile(r"\bretest\b|\brescore\b|\bretrain\b", re.I),
    re.compile(r"\bcandidate\s+[A-Z]\b"),
    re.compile(r"\bv(?![34]\b)[1-9]\b", re.I),  # corpus contract v3/v4 are not external version refs
    re.compile(r"\bsecond run\b|\bthird run\b|\bprevious run\b", re.I),
    re.compile(r"/home/sumama/MegaBitFT|/home/sumama/Private/MegaBit"),
]
# External benchmarks may be referenced by the evaluation adapter only, never
# by a data builder or a config.
BANNED_IN_DATA = re.compile(
    r"gsm8k|oasst|glaive|toolace|mbpp|evalplus|\blcb\b|ifeval", re.I
)
DATA_FILES = {
    "src/mbft/corpus.py", "src/mbft/data_cpt.py", "src/mbft/data_sft.py",
    "README.md", "configs/cpt.yaml", "configs/sft.yaml",
}
ALLOWED_SUFFIXES = {".py", ".md", ".yaml", ".yml", ".toml", ".jsonl"}


def _source_files() -> list[Path]:
    return sorted(
        p
        for p in ROOT.rglob("*")
        if p.is_file()
        and p.suffix in ALLOWED_SUFFIXES
        and ".git" not in p.parts
        and ".github" not in p.parts
        and "build" not in p.parts
        and "Finetuning-results" not in p.parts
        and "fixtures" not in p.parts  # generated, digest-verified by mbft fixtures verify
        and p.name != "test_isolation.py"
        and p.name not in {"REMEDIATION_PLAN_FINETUNE.md", "REMAINING_WORK.txt"}
    )


def test_no_banned_references() -> None:
    problems: list[str] = []
    for path in _source_files():
        rel = str(path.relative_to(ROOT))
        text = path.read_text(encoding="utf-8", errors="replace")
        patterns = list(BANNED)
        if rel in DATA_FILES:
            patterns.append(BANNED_IN_DATA)
        for pattern in patterns:
            match = pattern.search(text)
            if match:
                problems.append(
                    f"{rel}: {pattern.pattern!r} matched {match.group(0)!r}"
                )
    assert not problems, "\n".join(problems)


def test_no_cross_tree_imports() -> None:
    problems = []
    for path in ROOT.rglob("*.py"):
        if "build" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith(("import ", "from ")):
                if any(
                    token in stripped
                    for token in ("MegaBitFT", "megabit.", "Private.MegaBit")
                ):
                    problems.append(f"{path}: {stripped}")
    assert not problems, "\n".join(problems)


def test_no_orphan_modules() -> None:

    cli = (ROOT / "src" / "mbft" / "cli.py").read_text(encoding="utf-8")
    tests = "\n".join(
        p.read_text(encoding="utf-8", errors="replace")
        for p in (ROOT / "tests").glob("test_*.py")
    )
    haystack = cli + "\n" + tests
    orphans = []
    for path in sorted((ROOT / "src" / "mbft").glob("*.py")):
        if path.name == "__init__.py":
            continue
        if path.stem not in haystack:
            orphans.append(path.name)
    assert not orphans, f"orphan modules: {orphans}"


def test_no_unused_evaluation_config() -> None:
    import yaml

    sources = "\n".join(
        p.read_text(encoding="utf-8", errors="replace")
        for p in (ROOT / "src" / "mbft").glob("*.py")
    )
    unused = []
    for name in ("cpt.yaml", "sft.yaml"):
        data = yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))
        for key in (data.get("evaluation") or {}):
            if key not in sources:
                unused.append(f"{name}:{key}")
    assert not unused, f"unused evaluation keys: {unused}"
