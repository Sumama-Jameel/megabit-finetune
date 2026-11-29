from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _calls(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                names.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                names.add(node.func.attr)
    return names


def test_train_entry_points_wire_postchecks() -> None:
    for name in ("train_cpt.py", "train_sft.py"):
        calls = _calls(ROOT / "src" / "mbft" / name)
        assert "run_postchecks" in calls
        assert "load_report" in calls
        assert "verify_checkpoint" in calls or "run_postchecks" in calls


def test_sft_wires_merge_and_eval() -> None:
    text = (ROOT / "src" / "mbft" / "train_sft.py").read_text(encoding="utf-8")
    assert "merge_adapter" in text
    assert "evaluate_path" in text
    assert "adapter_dir=checkpoint_dir" in text


def test_cli_wires_verify_and_select() -> None:
    text = (ROOT / "src" / "mbft" / "cli.py").read_text(encoding="utf-8")
    assert '"verify-run"' in text
    assert '"select"' in text
    assert "select_checkpoint" in text
