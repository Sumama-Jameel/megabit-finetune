from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _make_corpus(tmp_path: Path) -> Path:
    ep_id = "net-case"
    directory = tmp_path / "episodes" / ep_id
    (directory / "evidence").mkdir(parents=True)
    row = {
        "id": ep_id,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "do it"},
            {"role": "assistant", "content": "done"},
        ],
        "tools": [],
        "metadata": {"split": "network_dependent"},
        "verification": {"passed": True},
    }
    (directory / f"{ep_id}.sample.jsonl").write_text(
        json.dumps(row) + "\n", encoding="utf-8"
    )
    (directory / "evidence" / "network_dependent.json").write_text(
        json.dumps({"external_hosts": ["example.test"]}) + "\n", encoding="utf-8"
    )
    (directory / "evidence" / "network_replay.json").write_text(
        json.dumps(
            {
                "network_used": True,
                "environment": "host",
                "runs": [
                    {
                        "command": "python -m pytest -q",
                        "exit_code": 0,
                        "passed": 3,
                        "output_tail": "3 passed",
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return tmp_path


def test_network_tests_only_runner(tmp_path) -> None:
    corpus_dir = _make_corpus(tmp_path)
    out = tmp_path / "out"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "run_network_tests.py"),
            "--corpus",
            str(corpus_dir),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout)["mode"] == "recorded"
    record = json.loads((out / "net-case" / "test_run.json").read_text())
    assert record["internet"] == "tests_only"
    assert record["api_calls"] is False
    assert record["episode_runs"] is False
    assert record["command"] == "python -m pytest -q"
    assert record["external_hosts"] == ["example.test"]
    assert len(record["runs"]) == 1
    assert (out / "net-case" / "TESTING.md").is_file()
