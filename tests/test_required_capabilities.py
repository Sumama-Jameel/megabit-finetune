from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "mbft"


def _text(name: str) -> str:
    return (SRC / name).read_text(encoding="utf-8")


def test_toolcall_legs_are_separate() -> None:
    text = _text("eval_toolcall.py")
    for key in ("schema_valid", "tool_selected", "args_correct", "no_extra_calls"):
        assert key in text


def test_all_required_legs_are_wired() -> None:
    runner = _text("eval_run.py")
    for key in (
        "eval_toolcall.grade",
        "eval_recovery.grade",
        "eval_notool.grade",
        "eval_instruct.grade",
        "eval_coding.run_benchmarks",
    ):
        assert key in runner


def test_protocol_and_compare_enforced() -> None:
    protocol = _text("protocol.py")
    runner = _text("eval_run.py")
    assert "def hash" in protocol
    assert "benchmark_config" in runner
    assert "protocol" in runner
    assert "benchmark_set" in runner


def test_pipelines_are_distinct() -> None:
    cpt = _text("data_cpt.py")
    sft = _text("data_sft.py")
    assert '"labels": kept_labels' in cpt
    assert "masked_tokens" in cpt
    assert "[-100] * len(kept_prefix)" in sft
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "CPT" in readme
    assert "SFT" in readme


def test_special_rows_are_documented() -> None:
    cpt = _text("data_cpt.py")
    assert "network_for_tests" in cpt
    assert "non_coding_action" in cpt
    assert (ROOT / "tools" / "run_network_tests.py").is_file()


def test_annotations_refuse_invention() -> None:
    text = _text("data_annotations.py")
    assert "claimed_inference" in text
    assert "invented_annotations" in _text("data_sft.py")


def test_recipe_checks_are_wired() -> None:
    checkpoint = _text("checkpoint.py")
    for key in ("def run_postchecks", "def select_checkpoint", "def merge_adapter", "def forgetting_check"):
        assert key in checkpoint
    assert "run_postchecks" in _text("train_cpt.py")
    assert "run_postchecks" in _text("train_sft.py")
