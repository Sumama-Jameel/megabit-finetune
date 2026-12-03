"""Versioned evaluation reports, validation, atomic writes, and summaries."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

from .errors import IntegrityError
from .hashing import sha256_json

SCHEMA_VERSION = 3
LEGS = ("toolcall", "recovery", "notool", "instruct", "coding")
COMPARABILITY_KEYS = (
    "system_hash",
    "max_cases",
    "sandbox",
    "allow_unsafe",
    "benchmark_model_hash",
)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def validate_report(report: dict[str, Any]) -> None:
    if not isinstance(report, dict):
        raise IntegrityError("report must be a mapping")
    try:
        version = int(report.get("schema_version", 0))
    except (TypeError, ValueError) as exc:
        raise IntegrityError("report schema_version must be an integer") from exc
    if version != SCHEMA_VERSION:
        raise IntegrityError("report schema_version must be 3")
    mode = report.get("mode")
    if mode not in ("real", "smoke"):
        raise IntegrityError("report mode must be real or smoke")
    model = report.get("model")
    if not isinstance(model, dict) or not model.get("kind"):
        raise IntegrityError("report.model.kind is required")
    if mode == "real" and model.get("kind") not in ("base", "adapter", "merged"):
        raise IntegrityError("real report requires a real model kind")
    if mode == "smoke" and model.get("kind") != "smoke":
        raise IntegrityError("smoke report requires model.kind smoke")
    if not isinstance(report.get("protocol_hash"), str) or not report["protocol_hash"]:
        raise IntegrityError("report.protocol_hash is required")
    legs = report.get("legs")
    if not isinstance(legs, dict):
        raise IntegrityError("report.legs is required")
    for name in LEGS:
        if name not in legs:
            raise IntegrityError(f"report.legs.{name} is required")
        leg = legs[name]
        if not isinstance(leg, dict):
            raise IntegrityError(f"report.legs.{name} must be a mapping")
        for key in ("total", "passed", "failed"):
            value = leg.get(key)
            if not _is_int(value) or cast(int, value) < 0:
                raise IntegrityError(f"report.legs.{name}.{key} must be a non-negative integer")
        total = int(leg["total"])
        passed = int(leg["passed"])
        failed = int(leg["failed"])
        if passed > total or failed != total - passed:
            raise IntegrityError(f"report.legs.{name} counts are inconsistent")
        # A leg that did not run is not a score of zero. Older reports have no
        # status field; a non-empty leg is treated as ran, and an empty leg
        # must say not_run with a reason or it is rejected.
        status = leg.get("status")
        if status is None:
            # Older reports mark a skipped leg with skipped/reason instead of
            # a status field; accept that, but not a bare zero.
            if total:
                status = "ran"
            elif leg.get("skipped") is True or isinstance(leg.get("reason"), str):
                status = "not_run"
            elif isinstance(leg.get("benchmarks"), dict) and leg["benchmarks"]:
                # An external reference carries its scores in benchmarks, not
                # in case counts.
                status = "ran"
        if status not in ("ran", "not_run"):
            raise IntegrityError(
                f"report.legs.{name}.status must be ran or not_run")
        if status == "not_run":
            reason = leg.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                raise IntegrityError(
                    f"report.legs.{name}.reason is required when not_run")
            if total != 0:
                raise IntegrityError(
                    f"report.legs.{name}: not_run leg cannot carry counts")
        elif total == 0 and not (
            isinstance(leg.get("benchmarks"), dict) and leg["benchmarks"]
        ):
            raise IntegrityError(
                f"report.legs.{name}: zero cases must be status not_run")
    comparability = report.get("comparability")
    if not isinstance(comparability, dict):
        raise IntegrityError("report.comparability is required")
    for key in COMPARABILITY_KEYS:
        if key not in comparability:
            raise IntegrityError(f"report.comparability.{key} is required")
    if not isinstance(comparability.get("system_hash"), str):
        raise IntegrityError("report.comparability.system_hash must be a string")
    if comparability.get("max_cases") is not None and not _is_int(
        comparability.get("max_cases")
    ):
        raise IntegrityError("report.comparability.max_cases must be an integer or null")
    if not isinstance(comparability.get("sandbox"), str):
        raise IntegrityError("report.comparability.sandbox must be a string")
    if not isinstance(comparability.get("allow_unsafe"), bool):
        raise IntegrityError("report.comparability.allow_unsafe must be a boolean")
    if mode == "real":
        for key in ("fixtures", "tools", "benchmarks", "environment", "run_id"):
            if key not in report:
                raise IntegrityError(f"real report requires {key}")
        fixtures = report["fixtures"]
        if not isinstance(fixtures, dict):
            raise IntegrityError("report.fixtures must be a mapping")
        manifest = fixtures.get("manifest") or {}
        if not isinstance(manifest, dict) or not isinstance(manifest.get("sha256"), str):
            raise IntegrityError("real report requires a fixture manifest hash")
        if fixtures.get("verified") is not True:
            raise IntegrityError("real report requires verified fixtures")
        tools = report["tools"]
        if not isinstance(tools, dict) or not isinstance(
            tools.get("sha256_canonical"), str
        ):
            raise IntegrityError("real report requires a canonical tools hash")
        benchmarks = report["benchmarks"]
        if not isinstance(benchmarks, dict) or not isinstance(
            benchmarks.get("config_hash"), str
        ):
            raise IntegrityError("real report requires a benchmark config hash")
        if not isinstance(report.get("environment"), dict):
            raise IntegrityError("real report requires environment metadata")
        if not isinstance(report.get("run_id"), str) or not report["run_id"]:
            raise IntegrityError("real report requires run_id")
        lineage = model.get("lineage")
        if not isinstance(lineage, dict) or not isinstance(lineage.get("base_id"), str):
            raise IntegrityError("real report requires model lineage")


def comparable(left: dict[str, Any], right: dict[str, Any]) -> bool:
    for key in COMPARABILITY_KEYS:
        if (left.get("comparability") or {}).get(key) != (right.get("comparability") or {}).get(
            key
        ):
            return False
    return True


def write_report(path: str | Path, report: dict[str, Any]) -> Path:
    validate_report(report)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(target)
    return target


def read_report(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise IntegrityError(f"report not found: {p}")
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise IntegrityError(f"cannot parse report {p}: {exc}") from exc
    validate_report(payload)
    return payload


def report_digest(report: dict[str, Any]) -> str:
    return sha256_json(report)


def summary_markdown(report: dict[str, Any], comparison: dict[str, Any] | None = None) -> str:
    lines = [
        "# Evaluation summary",
        "",
        f"- Run: `{report.get('run_id')}`",
        f"- Arm: `{report.get('arm')}`",
        f"- Mode: `{report.get('mode')}`",
        f"- Model: `{(report.get('model') or {}).get('id')}`",
        f"- Report hash: `{report_digest(report)}`",
        "",
        "| Leg | Passed | Total | Failed |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name in LEGS:
        leg = report["legs"][name]
        lines.append(
            f"| {name} | {leg.get('passed', 0)} | {leg.get('total', 0)} | "
            f"{leg.get('failed', 0)} |"
        )
    coding = report["legs"]["coding"]
    results = coding.get("benchmarks") or {}
    if results:
        lines.extend(["", "## Coding benchmarks", "", "| Benchmark | Metric | Value |", "| --- | --- | ---: |"])
        for name, result in results.items():
            for metric, value in (result.get("metrics") or {}).items():
                lines.append(f"| {name} | metric `{metric}` | {value} |")
    if comparison:
        lines.extend(["", "## Base versus trained", "", "| Leg | Base | Trained | Delta |", "| --- | ---: | ---: | ---: |"])
        for name, delta in (comparison.get("deltas") or {}).items():
            lines.append(
                f"| {name} | {delta.get('base')} | {delta.get('trained')} | "
                f"{delta.get('delta'):+d} |"
            )
    lines.append("")
    return "\n".join(lines)
