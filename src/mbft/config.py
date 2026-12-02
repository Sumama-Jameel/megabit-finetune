"""Typed, fail-closed configuration loading."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

from .errors import ConfigError

DEFAULT_EVAL_CONFIG: dict[str, Any] = {
    "schema_version": 3,
    "decisive_parser": "strict",
    "general_legs": ["instruct", "coding"],
    "require_manifest": True,
    "sandbox": "docker",
    "allow_unsafe_execution": False,
    "max_cases": None,
    "benchmarks": {
        "evalplus": {
            "enabled": True,
            "dataset": "humaneval",
            "datasets": ["humaneval", "mbpp"],
            "backend": "hf",
            "greedy": True,
            "force_base_prompt": True,
            "mini": False,
            "max_new_tokens": 512,
            "parallel": 4,
            "docker_image": "ganler/evalplus:latest",
            "image_digest": "",
            "timeout_seconds": 7200,
        },
        "livecodebench": {
            "enabled": True,
            "release_version": "release_v6",
            "scenario": "codegeneration",
            "n": 1,
            "temperature": 0.0,
            "model_release_date": "",
            "docker_image": "mbft/lcb:latest",
            "image_digest": "",
            "timeout_seconds": 7200,
        },
    },
}


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_yaml(path: str | Path) -> dict[str, Any]:
    import yaml

    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"config file not found: {p}")
    try:
        payload = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except Exception as exc:
        raise ConfigError(f"cannot read config {p}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ConfigError(f"config root must be a mapping: {p}")
    return payload


def load_eval_config(
    path: str | Path | None = None, overrides: dict[str, Any] | None = None
) -> dict[str, Any]:
    raw = load_yaml(path) if path else {}
    evaluation = raw.get("evaluation", raw)
    if not isinstance(evaluation, dict):
        raise ConfigError("evaluation config must be a mapping")
    config = _merge(DEFAULT_EVAL_CONFIG, evaluation)
    if overrides:
        config = _merge(config, {k: v for k, v in overrides.items() if v is not None})
    validate_eval_config(config)
    return config


def validate_eval_config(config: dict[str, Any]) -> None:
    try:
        version = int(config.get("schema_version", 0))
    except (TypeError, ValueError) as exc:
        raise ConfigError("evaluation config schema_version must be an integer") from exc
    if version != 3:
        raise ConfigError("evaluation config schema_version must be 3")
    parser = config.get("decisive_parser")
    if parser not in ("strict", "tolerant"):
        raise ConfigError("decisive_parser must be strict or tolerant")
    sandbox = config.get("sandbox")
    if sandbox not in ("docker", "none"):
        raise ConfigError("sandbox must be docker or none")
    if not isinstance(config.get("require_manifest"), bool):
        raise ConfigError("require_manifest must be true or false")
    if not isinstance(config.get("allow_unsafe_execution"), bool):
        raise ConfigError("allow_unsafe_execution must be true or false")
    legs = config.get("general_legs")
    if not isinstance(legs, list) or not all(isinstance(x, str) for x in legs):
        raise ConfigError("general_legs must be a list of strings")
    max_cases = config.get("max_cases")
    if max_cases is not None and (
        isinstance(max_cases, bool) or not isinstance(max_cases, int) or max_cases <= 0
    ):
        raise ConfigError("max_cases must be a positive integer or null")
    benchmarks = config.get("benchmarks")
    if not isinstance(benchmarks, dict):
        raise ConfigError("benchmarks must be a mapping")
    for name, settings in benchmarks.items():
        if not isinstance(settings, dict):
            raise ConfigError(f"benchmark {name} must be a mapping")
        if not isinstance(settings.get("enabled"), bool):
            raise ConfigError(f"benchmark {name}.enabled must be true or false")
        timeout = settings.get("timeout_seconds")
        if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
            raise ConfigError(f"benchmark {name}.timeout_seconds must be positive")
        if sandbox == "docker" and settings.get("enabled"):
            image = settings.get("docker_image")
            digest = settings.get("image_digest")
            if not isinstance(image, str) or not image.strip():
                raise ConfigError(f"benchmark {name}.docker_image is required")
            if not isinstance(digest, str):
                raise ConfigError(f"benchmark {name}.image_digest must be a string")
        if name == "evalplus" and settings.get("enabled"):
            datasets = settings.get("datasets")
            if datasets is not None and (
                not isinstance(datasets, list)
                or not datasets
                or not all(isinstance(item, str) for item in datasets)
            ):
                raise ConfigError(f"benchmark {name}.datasets must be a list of strings")
            max_new_tokens = settings.get("max_new_tokens")
            if max_new_tokens is not None and (
                isinstance(max_new_tokens, bool)
                or not isinstance(max_new_tokens, int)
                or max_new_tokens <= 0
            ):
                raise ConfigError(
                    f"benchmark {name}.max_new_tokens must be a positive integer"
                )
            parallel = settings.get("parallel")
            if parallel is not None and (
                isinstance(parallel, bool)
                or not isinstance(parallel, int)
                or parallel <= 0
            ):
                raise ConfigError(f"benchmark {name}.parallel must be a positive integer")
    if sandbox == "none" and not config.get("allow_unsafe_execution"):
        raise ConfigError("sandbox none requires allow_unsafe_execution: true")
