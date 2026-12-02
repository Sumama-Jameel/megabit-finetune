"""Official EvalPlus integration."""

from __future__ import annotations

import hashlib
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
    pinned_image_reference,
    resolve_local_model_path,
    run_command,
)

FOUR_WAY_METRIC = "evalplus_four_way_average"
FOUR_WAY_FORMULA = (
    "mean(humaneval_base_pass_at_1, humaneval_plus_pass_at_1, "
    "mbpp_base_pass_at_1, mbpp_plus_pass_at_1) * 100"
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


def _settings_datasets(settings: dict[str, Any]) -> list[str]:
    configured = settings.get("datasets")
    if isinstance(configured, list) and configured:
        datasets = [str(item) for item in configured]
    elif isinstance(configured, str) and configured:
        datasets = [configured]
    else:
        datasets = [str(settings.get("dataset") or "humaneval")]
    if any(dataset not in ("humaneval", "mbpp") for dataset in datasets):
        raise BenchmarkError(f"unsupported EvalPlus datasets: {datasets}")
    return datasets


def _flags(settings: dict[str, Any]) -> list[str]:
    flags: list[str] = []
    if settings.get("greedy", True):
        flags.append("--greedy")
    if settings.get("force_base_prompt", False):
        flags.append("--force-base-prompt")
    if settings.get("mini", False):
        flags.append("--mini")
    max_new_tokens = settings.get("max_new_tokens")
    if max_new_tokens is not None:
        flags.extend(["--max-new-tokens", str(max_new_tokens)])
    parallel = settings.get("parallel")
    if parallel is not None:
        flags.extend(["--parallel", str(parallel)])
    return flags


def _metric_definition() -> dict[str, Any]:
    return {
        "name": FOUR_WAY_METRIC,
        "unit": "percent",
        "formula": FOUR_WAY_FORMULA,
        "datasets": ["humaneval", "mbpp"],
        "decoding": "greedy",
        "prompt": "direct_completion",
        "mini": False,
        "dataset_versions": {
            "humaneval_plus": "v0.1.10",
            "mbpp_plus": "v0.2.0",
        },
    }


def _four_way_average(metrics: dict[str, float | int]) -> float | None:
    keys = (
        "humaneval_base_pass_at_1",
        "humaneval_plus_pass_at_1",
        "mbpp_base_pass_at_1",
        "mbpp_plus_pass_at_1",
    )
    values = [metrics.get(key) for key in keys]
    if not all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in values):
        return None
    numbers = [float(value) for value in values if isinstance(value, (int, float))]
    return round(sum(numbers) / len(numbers) * 100, 6)


def _error_detail(process: dict[str, Any], command: list[str], log_path: Path) -> str:
    return (
        f"error={process.get('error')}\n"
        f"returncode={process.get('returncode')}\n"
        f"duration={process.get('duration_seconds')}\n"
        f"command={' '.join(command)}\n"
        f"log={log_path}\n"
        f"stderr={process.get('stderr') or ''}\n"
        f"stdout={process.get('stdout') or ''}"
    )[-8000:]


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

    datasets = _settings_datasets(settings)
    backend = str(settings.get("backend", "hf"))
    timeout = int(settings.get("timeout_seconds", 7200))
    local_model = resolve_local_model_path(model_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    flags = _flags(settings)

    image_digest: str | None = None
    image: str | None = None
    version: str | None = None
    if sandbox == "docker":
        digest = str(settings.get("image_digest") or "")
        if not digest.startswith("sha256:"):
            raise BenchmarkError("evalplus.image_digest must be pinned to sha256")
        image = pinned_image_reference(str(settings.get("docker_image") or ""), digest)
        image_digest = digest
        version = container_package_version(image, "evalplus")
    else:
        version = package_version("evalplus")

    metrics: dict[str, float | int] = {}
    total = 0
    passed = 0
    derived = False
    raw_outputs: list[dict[str, Any]] = []
    logs: dict[str, str] = {}
    first_command: list[str] = []

    for dataset in datasets:
        dataset_out = out / dataset
        dataset_out.mkdir(parents=True, exist_ok=True)
        log_path = (
            Path(log_dir) / f"evalplus_{dataset}.log"
            if log_dir
            else out / f"evalplus_{dataset}.log"
        )
        if sandbox == "docker" and image is not None:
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
                mounts=[(local_model, "/model", "ro"), (str(dataset_out), "/out", "rw")],
                workdir="/out",
            )
            process = run_command(
                command,
                cwd=dataset_out,
                timeout=timeout,
                log_path=log_path,
                container_name=name,
            )
        else:
            command = [
                "evalplus.evaluate",
                "--model",
                local_model,
                "--dataset",
                dataset,
                "--backend",
                backend,
                *flags,
            ]
            process = run_command(
                command,
                cwd=dataset_out,
                timeout=timeout,
                log_path=log_path,
                sanitize_env=True,
            )
        first_command = command or first_command
        logs[dataset] = str(log_path)
        if process.get("error") or process.get("returncode") != 0:
            return BenchmarkResult(
                name="evalplus",
                available=False,
                enabled=True,
                dataset="+".join(datasets),
                command=command,
                returncode=process.get("returncode"),
                duration_seconds=process.get("duration_seconds"),
                logs=logs,
                error=_error_detail(process, command, log_path),
                image_digest=image_digest,
                sandbox=sandbox,
            )
        output_path = _find_output(dataset_out)
        dataset_metrics, dataset_total, dataset_passed, dataset_hash, dataset_derived = _parse(
            output_path
        )
        for key, value in dataset_metrics.items():
            metrics[f"{dataset}_{key}"] = value
        total += dataset_total
        passed += dataset_passed
        derived = derived or dataset_derived
        raw_outputs.append(
            {
                "dataset": dataset,
                "path": str(output_path),
                "sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
                "release": dataset_hash,
            }
        )

    if set(datasets) == {"humaneval", "mbpp"}:
        average = _four_way_average(metrics)
        if average is not None:
            metrics["evalplus_average"] = average

    output_path_str = raw_outputs[0]["path"] if raw_outputs else None
    output_hash = raw_outputs[0]["sha256"] if raw_outputs else None
    return BenchmarkResult(
        name="evalplus",
        available=True,
        enabled=True,
        metrics=metrics,
        total=total,
        passed=passed,
        failed=max(total - passed, 0),
        dataset="+".join(datasets),
        release=raw_outputs[0]["release"] if raw_outputs else None,
        package_version=version,
        command=first_command,
        returncode=0,
        duration_seconds=None,
        output_path=output_path_str,
        output_sha256=output_hash,
        fingerprint=benchmark_fingerprint(
            name="evalplus",
            dataset="+".join(datasets),
            release=raw_outputs[0]["release"] if raw_outputs else None,
            package_version=version,
            settings=settings,
            image_digest=image_digest,
            sandbox=sandbox,
        ),
        logs=logs,
        derived=derived,
        image_digest=image_digest,
        sandbox=sandbox,
        metric_definition=_metric_definition() if set(datasets) == {"humaneval", "mbpp"} else {},
        raw_outputs=raw_outputs,
    )
