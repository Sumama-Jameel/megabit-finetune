"""Shared benchmark execution, sandboxing, and result normalization."""

from __future__ import annotations

import os
import resource
import shutil
import signal
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..errors import BenchmarkError
from ..hashing import sha256_file, sha256_json

SAFE_ENV_KEYS = frozenset(
    {
        "PATH",
        "HOME",
        "LANG",
        "LC_ALL",
        "TMPDIR",
        "DOCKER_HOST",
        "DOCKER_CONTEXT",
        "DOCKER_TLS_VERIFY",
        "DOCKER_CERT_PATH",
    }
)


@dataclass
class BenchmarkResult:
    name: str
    available: bool
    enabled: bool = True
    metrics: dict[str, float | int] = field(default_factory=dict)
    total: int = 0
    passed: int = 0
    failed: int = 0
    dataset: str | None = None
    release: str | None = None
    package_version: str | None = None
    command: list[str] = field(default_factory=list)
    returncode: int | None = None
    duration_seconds: float | None = None
    output_path: str | None = None
    output_sha256: str | None = None
    fingerprint: str | None = None
    logs: dict[str, str] = field(default_factory=dict)
    error: str | None = None
    derived: bool = False
    image_digest: str | None = None
    sandbox: str = "docker"
    metric_definition: dict[str, Any] = field(default_factory=dict)
    raw_outputs: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "available": self.available,
            "enabled": self.enabled,
            "metrics": self.metrics,
            "total": self.total,
            "passed": self.passed,
            "failed": self.failed,
            "dataset": self.dataset,
            "release": self.release,
            "package_version": self.package_version,
            "command": self.command,
            "returncode": self.returncode,
            "duration_seconds": self.duration_seconds,
            "output_path": self.output_path,
            "output_sha256": self.output_sha256,
            "fingerprint": self.fingerprint,
            "logs": self.logs,
            "error": self.error,
            "derived": self.derived,
            "image_digest": self.image_digest,
            "sandbox": self.sandbox,
            "metric_definition": self.metric_definition,
            "raw_outputs": self.raw_outputs,
        }


def resolve_local_model_path(model_id: str, revision: str | None = None) -> str:
    path = Path(model_id)
    if path.exists():
        return str(path.resolve())
    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:
        raise BenchmarkError(
            f"model {model_id!r} is not local and huggingface_hub is unavailable: {exc}"
        ) from exc
    try:
        return snapshot_download(repo_id=model_id, revision=revision)
    except Exception as exc:
        raise BenchmarkError(f"cannot download model snapshot {model_id}: {exc}") from exc


def _safe_environment(env: dict[str, str] | None) -> dict[str, str]:
    clean = {key: value for key, value in os.environ.items() if key in SAFE_ENV_KEYS}
    clean.update(env or {})
    return clean


def _resource_limits(timeout: int) -> Any:
    def apply() -> None:
        resource.setrlimit(resource.RLIMIT_AS, (16 * 1024**3, 16 * 1024**3))
        resource.setrlimit(resource.RLIMIT_CPU, (timeout + 30, timeout + 30))
        resource.setrlimit(resource.RLIMIT_FSIZE, (1024**3, 1024**3))
        resource.setrlimit(resource.RLIMIT_NPROC, (256, 256))

    return apply


def _write_log(
    log_path: str | Path | None,
    command: list[str],
    stdout: str,
    stderr: str,
) -> str | None:
    if not log_path:
        return None
    target = Path(log_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        f"$ {' '.join(command)}\n\n[stdout]\n{stdout}\n\n[stderr]\n{stderr}\n",
        encoding="utf-8",
    )
    return str(target)


def _kill(container_name: str | None, process: subprocess.Popen[str]) -> None:
    if container_name:
        subprocess.run(
            ["docker", "kill", container_name],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        subprocess.run(
            ["docker", "wait", container_name],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        return
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        process.kill()


def run_command(
    command: list[str],
    *,
    cwd: str | Path,
    timeout: int,
    log_path: str | Path | None = None,
    env: dict[str, str] | None = None,
    container_name: str | None = None,
    sanitize_env: bool = False,
) -> dict[str, Any]:
    started = time.time()
    child_env = _safe_environment(env) if sanitize_env else {**os.environ, **(env or {})}
    preexec = _resource_limits(timeout) if sanitize_env else None
    process = subprocess.Popen(
        command,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=child_env,
        start_new_session=container_name is None,
        preexec_fn=preexec,
    )
    error: str | None = None
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill(container_name, process)
        stdout, stderr = process.communicate(timeout=30)
        error = f"timeout after {timeout}s"
    except Exception as exc:
        _kill(container_name, process)
        stdout, stderr = process.communicate(timeout=30)
        error = str(exc)
    log = _write_log(log_path, command, stdout or "", stderr or "")
    return {
        "returncode": process.returncode,
        "duration_seconds": time.time() - started,
        "stdout": stdout or "",
        "stderr": stderr or "",
        "error": error,
        "log_path": log,
    }


def docker_available() -> bool:
    return shutil.which("docker") is not None


def docker_image_digest(image: str) -> str:
    if "@sha256:" in image:
        return "sha256:" + image.split("@sha256:", 1)[1]
    try:
        proc = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{index .RepoDigests 0}}", image],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except Exception as exc:
        raise BenchmarkError(f"cannot inspect image {image}: {exc}") from exc
    value = proc.stdout.strip()
    if proc.returncode != 0 or not value:
        raise BenchmarkError(f"image {image} has no pinned digest; run mbft benchmarks pin")
    if "@sha256:" not in value:
        raise BenchmarkError(f"image {image} has no registry digest")
    return "sha256:" + value.split("@sha256:", 1)[1]


def pinned_image_reference(image: str, digest: str) -> str:
    if not digest.startswith("sha256:"):
        raise BenchmarkError(f"invalid image digest: {digest}")
    base = image.split("@", 1)[0]
    return f"{base}@{digest}"


def container_package_version(image: str, package: str) -> str:
    code = (
        "import importlib.metadata as m; "
        f"print(m.version({package!r}))"
    )
    try:
        proc = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--network",
                "none",
                "--entrypoint",
                "python",
                image,
                "-c",
                code,
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except Exception as exc:
        raise BenchmarkError(f"cannot inspect package {package} in {image}: {exc}") from exc
    value = proc.stdout.strip()
    if proc.returncode != 0 or not value:
        raise BenchmarkError(f"package {package} not found in image {image}")
    return value


def docker_command(
    image: str,
    inner: list[str],
    *,
    mounts: list[tuple[str, str, str]],
    workdir: str,
    network: str = "none",
    pids_limit: int = 256,
    memory: str = "8g",
    cpus: int = 2,
) -> tuple[list[str], str]:
    name = f"mbft-{uuid.uuid4().hex[:12]}"
    command = [
        "docker",
        "run",
        "--rm",
        "--name",
        name,
        "--network",
        network,
        "--user",
        "10001:10001",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--init",
        "--pids-limit",
        str(pids_limit),
        "--memory",
        memory,
        "--cpus",
        str(cpus),
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=256m",
        "-w",
        workdir,
    ]
    for source, target, mode in mounts:
        command.extend(["-v", f"{Path(source).resolve()}:{target}:{mode}"])
    command.append(image)
    command.extend(inner)
    return command, name


def benchmark_fingerprint(
    *,
    name: str,
    dataset: str | None,
    release: str | None,
    package_version: str | None,
    settings: dict[str, Any],
    image_digest: str | None = None,
    sandbox: str = "docker",
) -> str:
    return sha256_json(
        {
            "name": name,
            "dataset": dataset,
            "release": release,
            "package_version": package_version,
            "image_digest": image_digest,
            "sandbox": sandbox,
            "settings": {
                key: value for key, value in settings.items() if key != "timeout_seconds"
            },
        }
    )


def output_record(path: str | Path) -> tuple[str, str]:
    p = Path(path)
    if not p.is_file():
        raise BenchmarkError(f"benchmark output not found: {p}")
    return str(p), sha256_file(p)
