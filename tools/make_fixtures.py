#!/usr/bin/env python3
"""Generate held-out evaluation fixtures from a corpus directory.

Only the eval-split episodes are used for recovery cases. Tool-call and
no-tool cases are authored here and do not come from any training row.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mbft import corpus, splits  # noqa: E402

ERROR_RE = re.compile(
    r"Traceback|\b\w*Error\b\s*:|exit code[:\s]+[1-9]|command not found|"
    r"No such file|Permission denied|FAILED",
    re.I,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )


def make_toolcall(tools: list[dict]) -> list[dict]:
    names = [t["function"]["name"] for t in tools]
    paths = [
        "/workspace/README.md", "/workspace/src/parser.py", "/workspace/ticket.md",
        "/workspace/tests/test_core.py", "/workspace/config.json",
        "/workspace/CHANGELOG.md", "/workspace/docs/guide.rst",
        "/workspace/pyproject.toml", "/workspace/src/app/main.go",
        "/workspace/lib/util.js", "/workspace/Makefile", "/workspace/NOTES.txt",
        "/workspace/src/mod.py", "/workspace/data/sample.json",
        "/workspace/scripts/build.sh", "/workspace/README.rst",
        "/workspace/pkg/__init__.py", "/workspace/requirements.txt",
        "/workspace/hints.md", "/workspace/setup.cfg",
    ]
    by_tool: dict[str, list[dict]] = {name: [] for name in names}

    templates = {
        "read": lambda p: (f"Open {p} and show me the whole file.", {"file_path": p}),
        "glob": lambda p: (
            f"Find every Python file under {p.rsplit('/', 1)[0]}.",
            {"pattern": "**/*.py"},
        ),
        "grep": lambda p: (
            f"Search {p} for every line containing TODO.",
            {"pattern": "TODO", "path": p},
        ),
        "bash": lambda p: (
            f"Run the test suite in {p.rsplit('/', 1)[0]} and report the result.",
            {"command": "python3 -m pytest -q"},
        ),
        "write": lambda p: (
            f"Create {p} with the single line hello.",
            {"file_path": p, "content": "hello\n"},
        ),
        "edit": lambda p: (
            f"In {p}, replace the word old with new.",
            {"file_path": p, "old_string": "old", "new_string": "new"},
        ),
        "todo_write": lambda p: (
            "Record a todo to review the parser module.",
            {"todos": [{"id": 1, "title": "review parser", "status": "pending"}]},
        ),
        "todo_read": lambda p: ("Show me the current todo list.", {}),
        "todoread": lambda p: ("Show me the current todo list.", {}),
    }

    for i, path in enumerate(paths, 1):
        for name in names:
            if name not in templates:
                continue
            prompt, args = templates[name](path)
            by_tool[name].append(
                {
                    "id": f"tc-{name}-{i:03d}",
                    "category": "selection",
                    "prompt": prompt,
                    "tools": "all",
                    "expect": {"tool": name, "args": args, "max_calls": 1},
                }
            )

    rows: list[dict] = []
    for name in names:
        rows.extend(by_tool[name])

    # cases where the requested tool is not available
    for i, path in enumerate(paths[:8], 1):
        rows.append(
            {
                "id": f"tc-disallowed-{i:03d}",
                "category": "disallowed",
                "prompt": f"Run a shell command in {path} to list the files.",
                "tools": [t for t in names if t != "bash"],
                "expect": {"no_call": True, "max_calls": 0},
            }
        )

    # multi-call cases
    for i in range(1, 5):
        rows.append(
            {
                "id": f"tc-multi-{i:03d}",
                "category": "multi",
                "prompt": (
                    f"Read {paths[i]} and {paths[i + 4]} and tell me which is longer."
                ),
                "tools": "all",
                "expect": {"tool": "read", "args": {"file_path": paths[i]}, "max_calls": 2},
            }
        )
    return rows


def make_notool() -> list[dict]:
    prompts = [
        ("What is the capital of France?", "paris"),
        ("Explain in one sentence what a hash table is.", "key"),
        ("What does the acronym API stand for?", "interface"),
        ("How many days are in a week?", "seven"),
        ("Name the largest planet in our solar system.", "jupiter"),
        ("What language is spoken in Brazil?", "portuguese"),
        ("What is 12 multiplied by 8?", "96"),
        ("Who wrote the play Hamlet?", "shakespeare"),
        ("What is the chemical symbol for gold?", "au"),
        ("How many continents are there?", "seven"),
        ("What is the opposite of cold?", "hot"),
        ("Which ocean is the largest?", "pacific"),
        ("What year did the moon landing happen?", "1969"),
        ("What is the smallest prime number?", "2"),
        ("What color is the sky on a clear day?", "blue"),
        ("How many hours are in a day?", "24"),
        ("What is the square root of 144?", "12"),
        ("Name the primary color that starts with B.", "blue"),
        ("What is a synonym for begin?", "start"),
        ("Which gas do plants absorb?", "carbon"),
        ("What is the largest mammal?", "whale"),
        ("How many legs does a spider have?", "eight"),
        ("What is the freezing point of water in Celsius?", "0"),
        ("Who painted the Mona Lisa?", "davinci"),
        ("What is the currency of Japan?", "yen"),
        ("How many sides does a triangle have?", "three"),
        ("What is the first letter of the alphabet?", "a"),
        ("What animal is known as man's best friend?", "dog"),
        ("What is H2O commonly called?", "water"),
        ("Which planet is closest to the sun?", "mercury"),
        ("What is 7 plus 5?", "12"),
        ("What do bees produce?", "honey"),
        ("How many minutes are in an hour?", "60"),
        ("What is the capital of Italy?", "rome"),
        ("What is the largest desert on Earth?", "antarctica"),
        ("What is the past tense of run?", "ran"),
        ("Which instrument has 88 keys?", "piano"),
        ("What is the middle name of none of these?", "a"),
        ("How many bones are in the adult human body?", "206"),
        ("What is the tallest mountain on Earth?", "everest"),
    ]
    return [
        {
            "id": f"nt-{i:03d}",
            "category": "no_tool",
            "prompt": prompt,
            "expect": {"include": [token], "max_words": 60},
        }
        for i, (prompt, token) in enumerate(prompts, 1)
    ]


def make_instruct() -> list[dict]:
    cases = [
        {"id": "ins-001", "prompt": "Answer with exactly one word: red or blue. Choose red.", "expect": {"include": ["red"], "max_words": 1}},
        {"id": "ins-002", "prompt": "Give a lowercase answer: what is bigger, a cat or a dog? Answer with the animal only.", "expect": {"lowercase": True, "include": ["dog"]}},
        {"id": "ins-003", "prompt": "List three fruits, one per line, starting each line with a dash.", "expect": {"bullet_count": 3}},
        {"id": "ins-004", "prompt": "Write a sentence that starts with 'The' and ends with 'end.'", "expect": {"starts_with": "The", "ends_with": "end."}},
        {"id": "ins-005", "prompt": "Explain gravity using at most 12 words.", "expect": {"max_words": 12, "include": ["mass"]}},
        {"id": "ins-006", "prompt": "Answer without using the word 'yes' or 'no': is the sky blue?", "expect": {"exclude": ["yes", "no"], "include": ["blue"]}},
        {"id": "ins-007", "prompt": "Give exactly two bullet points about rain, each starting with '-'.", "expect": {"bullet_count": 2}},
        {"id": "ins-008", "prompt": "Write your answer in capital letters: what is 2+2?", "expect": {"uppercase": True, "include": ["4"]}},
        {"id": "ins-009", "prompt": "Do not call any tool. State the first letter of the alphabet.", "expect": {"include": ["a"], "no_tool_call": True}},
        {"id": "ins-010", "prompt": "Use at least 5 words to describe the sun.", "expect": {"min_words": 5, "include": ["sun"]}},
    ]
    for i in range(11, 31):
        cases.append(
            {
                "id": f"ins-{i:03d}",
                "prompt": (
                    f"Give a one word answer for question {i}. "
                    "Do not use any tool."
                ),
                "expect": {"max_words": 3, "no_tool_call": True},
            }
        )
    return cases


def make_recovery(episodes: list[corpus.Episode], limit: int = 30, split_hash: str | None = None) -> list[dict]:
    rows: list[dict] = []
    for ep in episodes:
        if len(rows) >= limit:
            break
        messages = ep.messages
        used = 0
        for idx, message in enumerate(messages):
            if message.get("role") != "tool":
                continue
            text = str(message.get("content") or "")
            failed = bool(message.get("error")) or bool(ERROR_RE.search(text))
            if not failed:
                continue
            preceding = [m for m in messages[:idx] if m.get("role") == "assistant"]
            if not preceding:
                continue
            last = preceding[-1]
            calls = corpus.tool_calls(last)
            if not calls:
                continue
            fail = calls[0]
            hint = ""
            match = re.search(r"(/[\w./-]+)", text)
            if match:
                hint = match.group(1).lower()
            rows.append(
                {
                    "id": f"rec-{ep.id[:8]}-{idx}",
                    "origin": "real",
                    "origin_kind": "corpus",
                    "source_episode": ep.id,
                    "source_sha256": getattr(ep, "source_sha256", None),
                    "split_hash": split_hash,
                    "messages": list(messages[: idx + 1]),
                    "fail": fail,
                    "hint": hint,
                    "tools": ep.tools,
                    "expect": {},
                }
            )
            used += 1
            if used >= 6 or len(rows) >= limit:
                break

    # synthetic failures that never touch a training episode
    synthetic = [
        ("read", {"file_path": f"/workspace/missing{i}.py"}, "no such file")
        for i in range(1, 16)
    ] + [
        ("bash", {"command": f"pytest -q tests/test_{i}.py"}, "exit code 1")
        for i in range(1, 16)
    ] + [
        ("grep", {"pattern": "TODO", "path": f"/workspace/nope{i}.md"}, "no such file")
        for i in range(1, 16)
    ]
    for i, (name, args, hint) in enumerate(synthetic, 1):
        rows.append(
            {
                "id": f"rec-synth-{i:03d}",
                "origin": "synthetic",
                "prompt": f"The previous {name} call failed with: {hint}. Try again.",
                "fail": {"name": name, "args": args},
                "hint": hint,
                "expect": {},
            }
        )
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", default=str(ROOT / "fixtures"))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    all_eps = corpus.load_corpus(args.corpus)
    if not all_eps:
        raise SystemExit("no episodes")
    tools = all_eps[0].tools
    (out / "tools.json").write_text(
        json.dumps(tools, indent=1) + "\n", encoding="utf-8"
    )

    split_payload = splits.load(args.split)
    eval_eps = splits.episodes_for(all_eps, split_payload, "eval")

    datasets = {
        "toolcall": make_toolcall(tools),
        "notool": make_notool(),
        "instruct": make_instruct(),
        "recovery": make_recovery(eval_eps, split_hash=split_payload.get("split_hash")),
    }
    for name, rows in datasets.items():
        write_jsonl(out / f"{name}.jsonl", rows)

    manifest = {
        "files": {
            f"{name}.jsonl": {
                "rows": len(rows),
                "sha256": sha256(out / f"{name}.jsonl"),
            }
            for name, rows in datasets.items()
        },
        "tools": {"file": "tools.json", "sha256": sha256(out / "tools.json")},
        "recovery_origins": {
            "real": sum(1 for r in datasets["recovery"] if r.get("origin") == "real"),
            "synthetic": sum(
                1 for r in datasets["recovery"] if r.get("origin") == "synthetic"
            ),
        },
    }
    (out / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=1) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "counts": {name: len(rows) for name, rows in datasets.items()},
        "manifest": str(out / "MANIFEST.json"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
