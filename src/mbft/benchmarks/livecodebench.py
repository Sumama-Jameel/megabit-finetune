"""Official LiveCodeBench integration with a local-model compatibility shim."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

from ..errors import BenchmarkError
from ..hashing import sha256_file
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


def available(sandbox: str, settings: dict[str, Any]) -> tuple[bool, str | None]:
    if sandbox == "docker":
        if not docker_available():
            return False, "docker not found"
        if not settings.get("docker_image"):
            return False, "livecodebench docker_image not configured"
        return True, None
    if sandbox == "none":
        if importlib.util.find_spec("lcb_runner") is None:
            return False, "lcb_runner not installed"
        return True, None
    return False, f"unsupported sandbox: {sandbox}"


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _is_pass(row: dict[str, Any]) -> bool:
    graded = row.get("graded_list") or []
    return bool(graded) and all(bool(item) for item in graded)


def _parse(
    out_dir: Path,
) -> tuple[dict[str, float | int], int, int, bool, str | None, dict[str, str]]:
    root = out_dir / "output" / "mbft-local"
    eval_files = sorted(root.glob("*_eval.json"))
    if not eval_files:
        raise BenchmarkError(f"livecodebench eval output not found under {root}")
    payload = _read_json(eval_files[-1])
    if isinstance(payload, list):
        metrics_obj = payload[0] if payload and isinstance(payload[0], dict) else {}
    elif isinstance(payload, dict):
        metrics_obj = payload
    else:
        metrics_obj = {}
    metrics: dict[str, float | int] = {}
    for key in ("pass@1", "pass@5", "pass_at_1", "pass_at_5"):
        value = metrics_obj.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            metrics[key.replace("@", "_at_")] = value
    total = 0
    passed = 0
    derived = False
    artifact_hashes = {str(p.relative_to(out_dir)): sha256_file(p) for p in eval_files}
    eval_all_files = sorted(root.glob("*_eval_all.json"))
    for path in eval_all_files:
        artifact_hashes[str(path.relative_to(out_dir))] = sha256_file(path)
    if eval_all_files:
        rows = _read_json(eval_all_files[-1])
        if isinstance(rows, list):
            total = len(rows)
            passed = sum(1 for row in rows if isinstance(row, dict) and _is_pass(row))
    if total == 0:
        pass_at_1 = metrics.get("pass_at_1")
        detail = metrics_obj.get("detail") or {}
        if isinstance(detail, dict):
            total = sum(
                int(value.get("total", 0))
                for value in detail.values()
                if isinstance(value, dict)
            )
        if total and isinstance(pass_at_1, (int, float)):
            passed = int(round(float(pass_at_1) * total))
            derived = True
    release = metrics_obj.get("release_version")
    return metrics, total, passed, derived, str(release) if release else None, artifact_hashes


def run(
    model_path: str,
    out_dir: str | Path,
    settings: dict[str, Any],
    *,
    sandbox: str,
    allow_unsafe: bool = False,
    log_dir: str | Path | None = None,
) -> BenchmarkResult:
    ok, reason = available(sandbox, settings)
    if not ok:
        return BenchmarkResult(
            name="livecodebench",
            available=False,
            enabled=bool(settings.get("enabled", True)),
            error=reason,
            sandbox=sandbox,
        )
    if sandbox == "none" and not allow_unsafe:
        raise BenchmarkError("livecodebench sandbox none requires explicit unsafe permission")

    release = str(settings.get("release_version", "release_v6"))
    scenario = str(settings.get("scenario", "codegeneration"))
    n = int(settings.get("n", 1))
    temperature = float(settings.get("temperature", 0.0))
    model_release_date = str(settings.get("model_release_date") or "")
    if not model_release_date:
        raise BenchmarkError("livecodebench.model_release_date must be set for a real run")
    timeout = int(settings.get("timeout_seconds", 7200))
    local_model = resolve_local_model_path(model_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log_path = Path(log_dir) / "livecodebench.log" if log_dir else out / "livecodebench.log"

    flags = [
        "--model",
        "mbft-local",
        "--scenario",
        scenario,
        "--evaluate",
        "--release_version",
        release,
        "--n",
        str(n),
        "--temperature",
        str(temperature),
        "--model_release_date",
        model_release_date,
    ]
    host_command = [
        sys.executable,
        "-m",
        "mbft.benchmarks.lcb_runner_shim",
        *flags,
        "--local_model_path",
        local_model,
    ]
    docker_inner = [
        "python",
        "-m",
        "mbft.benchmarks.lcb_runner_shim",
        *flags,
        "--local_model_path",
        "/model",
    ]

    image_digest: str | None = None
    version: str | None = None
    if sandbox == "docker":
        digest = str(settings.get("image_digest") or "")
        if not digest.startswith("sha256:"):
            raise BenchmarkError("livecodebench.image_digest must be pinned to sha256")
        image = pinned_image_reference(str(settings.get("docker_image") or ""), digest)
        image_digest = digest
        command, name = docker_command(
            image,
            docker_inner,
            mounts=[
                (local_model, "/model", "ro"),
                (str(out.resolve()), "/workspace", "rw"),
            ],
            workdir="/workspace",
        )
        process = run_command(command, cwd=out, timeout=timeout, log_path=log_path, container_name=name)
        version = container_package_version(image, "lcb_runner")
    else:
        command = host_command
        process = run_command(
            host_command,
            cwd=out,
            timeout=timeout,
            log_path=log_path,
            sanitize_env=True,
        )
        version = package_version("lcb_runner")

    if process.get("error"):
        return BenchmarkResult(
            name="livecodebench",
            available=False,
            enabled=True,
            release=release,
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
            name="livecodebench",
            available=False,
            enabled=True,
            release=release,
            command=command,
            returncode=process.get("returncode"),
            duration_seconds=process.get("duration_seconds"),
            logs={"log": str(log_path)},
            error=(process.get("stderr") or process.get("stdout") or "")[-2000:],
            image_digest=image_digest,
            sandbox=sandbox,
        )
    metrics, total, passed, derived, output_release, artifact_hashes = _parse(out)
    eval_files = sorted((out / "output" / "mbft-local").glob("*_eval.json"))
    output_path_str, output_hash = output_record(eval_files[-1])
    logs = {"log": str(log_path), **artifact_hashes}
    return BenchmarkResult(
        name="livecodebench",
        available=True,
        enabled=True,
        metrics=metrics,
        total=total,
        passed=passed,
        failed=max(total - passed, 0),
        release=output_release or release,
        package_version=version,
        command=command,
        returncode=process.get("returncode"),
        duration_seconds=process.get("duration_seconds"),
        output_path=output_path_str,
        output_sha256=output_hash,
        fingerprint=benchmark_fingerprint(
            name="livecodebench",
            dataset=scenario,
            release=output_release or release,
            package_version=version,
            settings=settings,
            image_digest=image_digest,
            sandbox=sandbox,
        ),
        logs=logs,
        derived=derived,
        image_digest=image_digest,
        sandbox=sandbox,
    )
