"""Evaluation-only coding adapters.

Adapters are invoked only by the evaluator. They never read or write training
data. Results are normalized into one schema so both arms can be compared.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .errors import BenchmarkError


def config_hash(config: dict[str, Any]) -> str:
    blob = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def run_benchmarks(
    config: dict[str, Any],
    *,
    model_path: str,
    out_dir: str | Path,
    sandbox: str,
    allow_unsafe: bool = False,
) -> dict[str, Any]:
    """Run the real benchmark adapters and fail closed on unavailable legs."""

    from .benchmarks import evalplus, livecodebench

    if sandbox not in ("docker", "none"):
        raise BenchmarkError(f"unsupported sandbox: {sandbox}")
    if sandbox == "none" and not allow_unsafe:
        raise BenchmarkError("sandbox none requires explicit unsafe permission")
    benchmarks = config.get("benchmarks") or {}
    out = Path(out_dir)
    results: dict[str, dict[str, Any]] = {}
    for name, settings in benchmarks.items():
        if not isinstance(settings, dict) or not settings.get("enabled"):
            continue
        bench_out = out / name
        bench_out.mkdir(parents=True, exist_ok=True)
        if name == "evalplus":
            result = evalplus.run(
                model_path,
                bench_out,
                settings,
                sandbox=sandbox,
                allow_unsafe=allow_unsafe,
                log_dir=out / "logs",
            )
        elif name == "livecodebench":
            result = livecodebench.run(
                model_path,
                bench_out,
                settings,
                sandbox=sandbox,
                allow_unsafe=allow_unsafe,
                log_dir=out / "logs",
            )
        else:
            raise BenchmarkError(f"unknown benchmark: {name}")
        payload = result.to_dict()
        results[name] = payload
        if not payload.get("available"):
            raise BenchmarkError(
                f"benchmark {name} unavailable: {payload.get('error') or 'unknown error'}"
            )
    total = sum(int(result.get("total", 0)) for result in results.values())
    passed = sum(int(result.get("passed", 0)) for result in results.values())
    return {
        "total": total,
        "passed": passed,
        "failed": max(total - passed, 0),
        "benchmarks": results,
        "config_hash": config_hash({"benchmarks": benchmarks}),
        "enabled": sorted(results),
    }
