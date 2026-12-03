#!/usr/bin/env python3
"""Print a read-only capability matrix with evidence paths."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CAPABILITIES = [
    ("assistant-only supervised transcripts", "src/mbft/data_cpt.py", '"labels": kept_labels'),
    ("tool results preserved", "src/mbft/data_cpt.py", "ep.messages"),
    ("model serialization", "src/mbft/protocol.py", "apply_chat_template"),
    ("truncation and coverage", "src/mbft/data_cpt.py", "coverage"),
    ("recovery measured separately", "src/mbft/eval_run.py", "eval_recovery.grade"),
    ("tool schema validity", "src/mbft/eval_toolcall.py", "schema_valid"),
    ("tool selection", "src/mbft/eval_toolcall.py", "tool_selected"),
    ("tool arguments", "src/mbft/eval_toolcall.py", "args_correct"),
    ("no-tool answers", "src/mbft/eval_notool.py", "no_call"),
    ("coding evaluation", "src/mbft/eval_coding.py", "run_benchmarks"),
    ("instruction following", "src/mbft/eval_instruct.py", "checks"),
    ("single protocol", "src/mbft/protocol.py", "def hash"),
    ("comparable arms", "src/mbft/eval_run.py", "benchmark_config"),
    ("masked supervised targets", "src/mbft/data_sft.py", "-100"),
    ("explicit annotations only", "src/mbft/data_annotations.py", "claimed_inference"),
    ("network tests only", "tools/run_network_tests.py", "episode_runs"),
    ("optional action row", "src/mbft/data_cpt.py", "non_coding_action"),
    ("checkpoint verification", "src/mbft/checkpoint.py", "def verify_checkpoint"),
    ("merge versus adapter", "src/mbft/checkpoint.py", "def merge_adapter"),
    ("forgetting check", "src/mbft/checkpoint.py", "def forgetting_check"),
    ("evaluation based selection", "src/mbft/checkpoint.py", "def select_checkpoint"),
]


def main() -> int:
    print("capability | status | evidence")
    print("--- | --- | ---")
    missing = 0
    for name, rel, token in CAPABILITIES:
        path = ROOT / rel
        ok = path.is_file() and token in path.read_text(encoding="utf-8", errors="replace")
        missing += int(not ok)
        print(f"{name} | {'PASS' if ok else 'FAIL'} | {rel}")
    print(f"\nmissing: {missing}")
    return 0 if missing == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
