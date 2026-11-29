"""Evaluation-only coding adapters.

Adapters are invoked only by the evaluator. They never read or write training
data. Results are normalized into one schema so both arms can be compared.
"""

from __future__ import annotations

import hashlib
import json
import shlex
import subprocess
from typing import Any, Callable

Runner = Callable[[str], dict[str, Any]]


def config_hash(config: dict[str, Any]) -> str:
    blob = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def default_runner(command: str) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            shlex.split(command),
            capture_output=True,
            text=True,
            timeout=1800,
            check=False,
        )
    except Exception as exc:
        return {"available": False, "error": str(exc)}
    if proc.returncode != 0:
        error = (proc.stderr or proc.stdout)[-1000:]
        missing = (
            "No module named" in error
            or "not found" in error.lower()
            or "unknown command" in error.lower()
        )
        return {
            "available": not missing,
            "error": error,
        }
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError:
        payload = {"raw": proc.stdout[-1000:]}
    return {"available": True, **payload}


def normalize(name: str, result: dict[str, Any]) -> dict[str, Any]:
    if not result.get("available"):
        return {
            "name": name,
            "available": False,
            "reason": result.get("error", "unavailable"),
            "total": 0,
            "passed": 0,
            "failed": 0,
        }
    total = int(result.get("total") or 0)
    passed = int(result.get("passed") or 0)
    return {
        "name": name,
        "available": True,
        "reason": "error" if result.get("error") else "ok",
        "error": result.get("error"),
        "total": total,
        "passed": passed,
        "failed": total - passed,
    }


def run_all(
    config: dict[str, Any],
    runner: Runner | None = None,
) -> dict[str, Any]:
    """Run configured adapters and return a normalized multi-adapter result."""

    runner = runner or default_runner
    adapters = config.get("adapters") or {}
    results = []
    for name, settings in adapters.items():
        command = settings.get("command") if isinstance(settings, dict) else settings
        if not command:
            results.append(normalize(name, {"available": False, "error": "no_command"}))
            continue
        results.append(normalize(name, runner(command)))
    total = sum(r["total"] for r in results)
    passed = sum(r["passed"] for r in results)
    return {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "adapters": results,
        "config_hash": config_hash(config),
    }
