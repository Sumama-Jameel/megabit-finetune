#!/usr/bin/env python3
"""Run one network-dependent episode's tests, and nothing else.

The tool selects only the episode labelled ``network_dependent``. It uses the
recorded test command and recorded external hosts. It never calls a model,
never starts an episode, and never uses an API key. Internet is allowed only
for the test command when ``--execute`` is supplied with a workspace.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mbft import corpus  # noqa: E402

NETWORK_LABEL = "network_dependent"
TEST_COMMAND_KEYS = ("command", "cmd")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _test_command(episode: corpus.Episode) -> str:
    evidence = episode.path.parent / "evidence"
    replay = evidence / "network_replay.json"
    if replay.is_file():
        data = json.loads(replay.read_text(encoding="utf-8"))
        runs = data.get("runs") or []
        if runs:
            return str(runs[0].get("command") or runs[0].get("cmd") or "")
    harness = evidence / "harness.json"
    if harness.is_file():
        data = json.loads(harness.read_text(encoding="utf-8"))
        runs = data.get("runs") or []
        if runs:
            return str(runs[0].get("cmd") or "")
    raise SystemExit(f"no recorded test command for {episode.id}")


def _external_hosts(episode: corpus.Episode) -> list[str]:
    path = episode.path.parent / "evidence" / "network_dependent.json"
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data.get("external_hosts") or [])


def _recorded_runs(episode: corpus.Episode) -> list[dict]:
    path = episode.path.parent / "evidence" / "network_replay.json"
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for run in data.get("runs") or []:
        out.append(
            {
                "command": run.get("command") or run.get("cmd"),
                "exit_code": run.get("exit_code"),
                "passed": run.get("passed"),
                "output_tail": run.get("output_tail"),
                "network_used": bool(data.get("network_used")),
                "environment": data.get("environment"),
            }
        )
    return out


def _executed_runs(command: str, workspace: Path) -> list[dict]:
    started = time.time()
    proc = subprocess.run(
        shlex.split(command),
        cwd=str(workspace),
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
    )
    return [
        {
            "command": command,
            "exit_code": proc.returncode,
            "output_tail": (proc.stdout or proc.stderr)[-2000:],
            "network_used": True,
            "environment": "isolated_workspace",
            "seconds": round(time.time() - started, 3),
        }
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workspace", help="optional checked-out workspace")
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()

    episodes = corpus.load_corpus(args.corpus)
    selected = [ep for ep in episodes if ep.label == NETWORK_LABEL]
    if len(selected) != 1:
        raise SystemExit(f"expected one {NETWORK_LABEL} episode, found {len(selected)}")
    episode = selected[0]
    command = _test_command(episode)
    hosts = _external_hosts(episode)

    if args.execute:
        if not args.workspace or not Path(args.workspace).is_dir():
            raise SystemExit("--execute requires an existing --workspace")
        runs = _executed_runs(command, Path(args.workspace))
        mode = "executed"
    else:
        runs = _recorded_runs(episode)
        mode = "recorded"

    out = Path(args.out) / episode.id
    out.mkdir(parents=True, exist_ok=True)
    record = {
        "episode": episode.id,
        "label": episode.label,
        "source_sha256": sha256(episode.path),
        "command": command,
        "external_hosts": hosts,
        "internet": "tests_only",
        "mode": mode,
        "api_calls": False,
        "episode_runs": False,
        "runs": runs,
    }
    (out / "test_run.json").write_text(
        json.dumps(record, indent=1) + "\n", encoding="utf-8"
    )
    (out / "TESTING.md").write_text(
        "\n".join(
            [
                f"# Test run for {episode.id}",
                "",
                f"Command: `{command}`",
                "",
                "Internet is used only by this test command.",
                "No model is called. No episode is rerun.",
                "",
                f"Required hosts: {', '.join(hosts) or 'none recorded'}",
                "",
                f"Mode: {mode}",
                "",
                "This row is useful as an action trajectory. It is labelled so",
                "it can be removed by users who only want coding tasks.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(json.dumps({"episode": episode.id, "mode": mode, "runs": len(runs)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
