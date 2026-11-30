"""Official EvalPlus integration."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

from ..errors import BenchmarkError
from ..provenance import package_version
from .base import (
    BenchmarkResult,
    benchmark_fingerprint,
    container_package_version,
    docker_available,
    docker_command,
    output_record,
    pinned_image_reference,
    resolve_local_model_path,
    run_command,
)


def available(sandbox: str) -> tuple[bool, str | None]:
    if sandbox == "docker":
        if not docker_available():
            return False, "docker not found"
        return True, None
    if sandbox == "none":
        if importlib.util.find_spec("evalplus") is None:
            return False, "evalplus not installed"
        return True, None
    return False, f"unsupported sandbox: {sandbox}"


def _parse(path: Path) -> tuple[dict[str, float | int], int, int, str | None, bool]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    pass_at_k = payload.get("pass_at_k") or {}
    metrics: dict[str, float | int] = {}
    for arm in ("base", "plus"):
        values = pass_at_k.get(arm) or {}
        for key, value in values.items():
            if not isinstance(key, str):
                continue
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                metrics[f"{arm}_{key.replace('@', '_at_')}"] = value
    evaluations = payload.get("eval") or {}
    total = len(evaluations) if isinstance(evaluations, dict) else 0
    passed = 0
    for value in evaluations.values() if isinstance(evaluations, dict) else []:
        rows = value if isinstance(value, list) else [value]
        for row in rows:
            if not isinstance(row, dict):
                continue
            if row.get("plus_status") == "pass":
                passed += 1
                break
            if row.get("base_status") == "pass" and "plus_status" not in row:
                passed += 1
                break
    dataset_hash = payload.get("hash")
    derived = total == 0 and bool(metrics)
    return metrics, total, passed, str(dataset_hash) if dataset_hash else None, derived


def _find_output(out_dir: Path) -> Path:
    candidates = sorted(out_dir.rglob("*_eval_results.json"))
    if not candidates:
        candidates = sorted(out_dir.rglob("eval_results.json"))
    if not candidates:
        raise BenchmarkError("evalplus did not write an eval results file")
    return candidates[-1]


def run(
    model_path: str,
    out_dir: str | Path,
    settings: dict[str, Any],
    *,
    sandbox: str,
    allow_unsafe: bool = False,
    log_dir: str | Path | None = None,
) -> BenchmarkResult:
    ok, reason = available(sandbox)
    if not ok:
        return BenchmarkResult(
            name="evalplus",
            available=False,
            enabled=bool(settings.get("enabled", True)),
            error=reason,
            sandbox=sandbox,
        )
    if sandbox == "none" and not allow_unsafe:
        raise BenchmarkError("evalplus sandbox none requires explicit unsafe permission")

    dataset = str(settings.get("dataset", "humaneval"))
    backend = str(settings.get("backend", "hf"))
    timeout = int(settings.get("timeout_seconds", 7200))
    local_model = resolve_local_model_path(model_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log_path = Path(log_dir) / "evalplus.log" if log_dir else out / "evalplus.log"

    flags: list[str] = []
    if settings.get("greedy", True):
        flags.append("--greedy")
    if settings.get("force_base_prompt", False):
        flags.append("--force-base-prompt")
    if settings.get("mini", False):
        flags.append("--mini")

    inner = [
        "evalplus.evaluate",
        "--model",
        local_model,
        "--dataset",
        dataset,
        "--backend",
        backend,
        *flags,
    ]

    image_digest: str | None = None
    version: str | None = None
    if sandbox == "docker":
        digest = str(settings.get("image_digest") or "")
        if not digest.startswith("sha256:"):
            raise BenchmarkError("evalplus.image_digest must be pinned to sha256")
        image = pinned_image_reference(str(settings.get("docker_image") or ""), digest)
        image_digest = digest
        container_inner = [
            "evalplus.evaluate",
            "--model",
            "/model",
            "--dataset",
            dataset,
            "--backend",
            backend,
            *flags,
        ]
        command, name = docker_command(
            image,
            container_inner,
            mounts=[
                (local_model, "/model", "ro"),
                (str(out.resolve()), "/out", "rw"),
            ],
            workdir="/out",
        )
        process = run_command(command, cwd=out, timeout=timeout, log_path=log_path, container_name=name)
        version = container_package_version(image, "evalplus")
    else:
        command = inner
        process = run_command(
            inner,
            cwd=out,
            timeout=timeout,
            log_path=log_path,
            sanitize_env=True,
        )
        version = package_version("evalplus")

    if process.get("error"):
        return BenchmarkResult(
            name="evalplus",
            available=False,
            enabled=True,
            dataset=dataset,
            command=command,
            returncode=process.get("returncode"),
            duration_seconds=process.get("duration_seconds"),
            logs={"log": str(log_path)},
            error=str(process["error"]),
            image_digest=image_digest,
            sandbox=sandbox,
        )
    if process.get("returncode") != 0:
        return BenchmarkResult(
            name="evalplus",
            available=False,
            enabled=True,
            dataset=dataset,
            command=command,
            returncode=process.get("returncode"),
            duration_seconds=process.get("duration_seconds"),
            logs={"log": str(log_path)},
            error=(process.get("stderr") or process.get("stdout") or "")[-2000:],
            image_digest=image_digest,
            sandbox=sandbox,
        )
    output_path = _find_output(out)
    metrics, total, passed, dataset_hash, derived = _parse(output_path)
    output_path_str, output_hash = output_record(output_path)
    return BenchmarkResult(
        name="evalplus",
        available=True,
        enabled=True,
        metrics=metrics,
        total=total,
        passed=passed,
        failed=max(total - passed, 0),
        dataset=dataset,
        release=dataset_hash,
        package_version=version,
        command=command,
        returncode=process.get("returncode"),
        duration_seconds=process.get("duration_seconds"),
        output_path=output_path_str,
        output_sha256=output_hash,
        fingerprint=benchmark_fingerprint(
            name="evalplus",
            dataset=dataset,
            release=dataset_hash,
            package_version=version,
            settings=settings,
            image_digest=image_digest,
            sandbox=sandbox,
        ),
        logs={"log": str(log_path)},
        derived=derived,
        image_digest=image_digest,
        sandbox=sandbox,
    )
