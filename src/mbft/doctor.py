"""Preflight checks for local CPU, GPU, and benchmark machines."""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path
from typing import Any

from .config import load_eval_config
from .fixtures import fixture_metadata
from .provenance import environment


def _module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def run_doctor(
    *,
    target: str = "auto",
    fixtures: str | Path = "fixtures",
    tools: str | Path | None = None,
    require_manifest: bool = True,
    needs_adapter: bool = False,
    require_gpu: bool = True,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    if target not in ("auto", "cpu", "gpu", "eval", "bench", "sandbox"):
        raise ValueError("target must be auto, cpu, gpu, eval, bench, or sandbox")
    env = environment(Path.cwd())
    gpu_available = bool((env.get("gpu") or {}).get("available"))
    if target == "auto":
        target = "gpu" if gpu_available else "cpu"
    checks: list[dict[str, Any]] = []

    def check(name: str, ok: bool, detail: Any = None) -> None:
        checks.append({"name": name, "ok": ok, "detail": detail})

    check("python>=3.10", sys.version_info >= (3, 10), sys.version.split()[0])
    check("pyyaml", _module("yaml"), None)
    check("jsonschema", _module("jsonschema"), None)
    if target in ("gpu", "eval"):
        check("torch", _module("torch"), None)
        check("transformers", _module("transformers"), None)
        if target == "gpu" or needs_adapter:
            check("peft", _module("peft"), None)
        if target == "gpu" or require_gpu:
            check("cuda", gpu_available, env.get("gpu"))
    if target == "bench":
        check("docker", shutil.which("docker") is not None, shutil.which("docker"))
        config = load_eval_config(config_path) if config_path else {}
        sandbox = config.get("sandbox", "docker")
        disabled = []
        for name, settings in (config.get("benchmarks") or {}).items():
            if not settings.get("enabled"):
                disabled.append({"name": name, "reason": settings.get("reason") or "disabled"})
                continue
            # enabled but unpinned is a configuration error, caught at doctor time
            digest = str(settings.get("image_digest") or "")
            check(
                f"{name}.image_digest",
                sandbox == "none" or digest.startswith("sha256:"),
                digest or "enabled but unpinned; run `mbft benchmarks pin`",
            )
            if name == "livecodebench":
                release_date = str(settings.get("model_release_date") or "").strip()
                check(
                    "livecodebench.model_release_date",
                    bool(release_date),
                    release_date or "livecodebench.model_release_date must be set for a real run",
                )
            if sandbox == "none":
                if name == "evalplus":
                    check("evalplus.import", _module("evalplus"), None)
                if name == "livecodebench":
                    check("lcb_runner.import", _module("lcb_runner"), None)
        check("benchmarks.disabled_loud", True, disabled)
    if target == "sandbox":
        check("docker", shutil.which("docker") is not None, shutil.which("docker"))
        config = load_eval_config(config_path) if config_path else {}
        sandbox = config.get("sandbox", "docker")
        check("sandbox.docker", sandbox == "docker" or bool(config.get("allow_unsafe_execution")), sandbox)
        if sandbox == "none":
            check("unsafe.permission", bool(config.get("allow_unsafe_execution")), None)
    if require_manifest:
        tools_path = tools or Path(fixtures) / "tools.json"
        meta = fixture_metadata(fixtures, tools_path)
        check("fixture_manifest", meta["verified"], meta["errors"])
    failures = [item for item in checks if not item["ok"]]
    return {
        "target": target,
        "ok": not failures,
        "checks": checks,
        "failures": failures,
        "environment": env,
    }
