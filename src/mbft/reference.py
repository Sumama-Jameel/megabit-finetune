"""Published external reference validation and comparison."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .errors import IntegrityError
from .report import validate_report

REFERENCE_SCHEMA_VERSION = 1
REFERENCE_KIND = "published_official_reference"
METRIC_NAME = "evalplus_four_way_average"
METRIC_KEY = "EvalPlus"
METRIC_UNIT = "percent"
METRIC_DATASETS = ["humaneval", "mbpp"]
METRIC_FORMULA = (
    "mean(humaneval_base_pass_at_1, humaneval_plus_pass_at_1, "
    "mbpp_base_pass_at_1, mbpp_plus_pass_at_1) * 100"
)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _gate(name: str, ok: bool, detail: Any, status: str | None = None) -> dict[str, Any]:
    gate: dict[str, Any] = {"name": name, "ok": ok, "detail": detail}
    if status:
        gate["status"] = status
    return gate


def validate_external_reference(reference: dict[str, Any]) -> None:
    if not isinstance(reference, dict):
        raise IntegrityError("external reference must be a mapping")
    if reference.get("schema_version") != REFERENCE_SCHEMA_VERSION:
        raise IntegrityError("external reference schema_version must be 1")
    if reference.get("kind") != REFERENCE_KIND:
        raise IntegrityError(f"external reference kind must be {REFERENCE_KIND}")
    if not isinstance(reference.get("model"), str) or not reference["model"]:
        raise IntegrityError("external reference model is required")
    source = reference.get("source")
    if not isinstance(source, dict):
        raise IntegrityError("external reference source is required")
    for key in ("name", "table", "url"):
        if not source.get(key):
            raise IntegrityError(f"external reference source.{key} is required")
    if not isinstance(reference.get("retrieved"), str) or not reference["retrieved"]:
        raise IntegrityError("external reference retrieved date is required")
    benchmarks = reference.get("benchmarks")
    if not isinstance(benchmarks, dict):
        raise IntegrityError("external reference benchmarks must be a mapping")
    value = benchmarks.get(METRIC_KEY)
    if not _is_number(value):
        raise IntegrityError(f"external reference {METRIC_KEY} must be numeric")
    if reference.get("model_revision_published") is not True:
        if reference.get("model_revision_published") is not False:
            raise IntegrityError("model_revision_published must be a boolean")
    if reference.get("external_reference_supported") is not True:
        raise IntegrityError("external_reference_supported must be true")
    if reference.get("strict_mbft_compare_supported") is not False:
        raise IntegrityError("strict_mbft_compare_supported must be false")
    definition = reference.get("metric_definition")
    if not isinstance(definition, dict):
        raise IntegrityError("external reference metric_definition is required")
    expected = {
        "name": METRIC_NAME,
        "unit": METRIC_UNIT,
        "formula": METRIC_FORMULA,
        "datasets": METRIC_DATASETS,
        "decoding": "greedy",
        "prompt": "direct_completion",
        "mini": False,
    }
    for key, required in expected.items():
        if definition.get(key) != required:
            raise IntegrityError(f"external reference metric_definition.{key} is invalid")
    versions = definition.get("dataset_versions")
    if not isinstance(versions, dict):
        raise IntegrityError("external reference dataset_versions is required")
    if versions.get("humaneval_plus") != "v0.1.10":
        raise IntegrityError("external reference HumanEval Plus version must be v0.1.10")
    if versions.get("mbpp_plus") != "v0.2.0":
        raise IntegrityError("external reference MBPP Plus version must be v0.2.0")
    supporting = reference.get("supporting_sources")
    if not isinstance(supporting, list) or not all(isinstance(item, str) for item in supporting):
        raise IntegrityError("external reference supporting_sources must be strings")


def load_reference(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    if not target.is_file():
        raise IntegrityError(f"external reference not found: {target}")
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except Exception as exc:
        raise IntegrityError(f"cannot parse external reference {target}: {exc}") from exc
    validate_external_reference(payload)
    return payload


def _local_metric(report: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    legs = report.get("legs") or {}
    coding = legs.get("coding") or {}
    benchmarks = coding.get("benchmarks") or {}
    result = benchmarks.get("evalplus") or {}
    metrics = result.get("metrics") or {}
    return metrics.get("evalplus_average"), result.get("metric_definition") or {}


def compare_external(reference: dict[str, Any], report: dict[str, Any]) -> dict[str, Any]:
    validate_external_reference(reference)
    validate_report(report)

    local_value, local_definition = _local_metric(report)
    reference_value = (reference.get("benchmarks") or {})[METRIC_KEY]
    reference_definition = reference["metric_definition"]
    model = report.get("model") or {}
    lineage = model.get("lineage") or {}
    local_model_id = str(model.get("id") or lineage.get("base_id") or "")

    gates: list[dict[str, Any]] = []
    gates.append(
        _gate(
            "reference.kind",
            reference.get("kind") == REFERENCE_KIND,
            reference.get("kind"),
        )
    )
    gates.append(
        _gate(
            "report.mode",
            report.get("mode") == "real",
            report.get("mode"),
        )
    )
    gates.append(
        _gate(
            "model.id",
            reference.get("model") == local_model_id,
            {"reference": reference.get("model"), "report": local_model_id},
        )
    )
    gates.append(
        _gate(
            "model.lineage",
            reference.get("model") == lineage.get("base_id"),
            {"reference": reference.get("model"), "report": lineage.get("base_id")},
        )
    )
    if reference.get("model_revision_published") is True:
        gates.append(
            _gate(
                "model.revision",
                bool(reference.get("model_revision"))
                and reference.get("model_revision") == lineage.get("base_revision"),
                {
                    "reference": reference.get("model_revision"),
                    "report": lineage.get("base_revision"),
                },
            )
        )
    else:
        gates.append(
            _gate(
                "model.revision",
                True,
                {
                    "reference": None,
                    "report": lineage.get("base_revision"),
                    "note": "published reference does not identify a revision",
                },
                status="unknown",
            )
        )

    definition_ok = local_definition == reference_definition
    gates.append(
        _gate(
            "metric.definition",
            definition_ok,
            {"reference": reference_definition, "report": local_definition},
        )
    )
    gates.append(
        _gate(
            "metric.available",
            _is_number(local_value),
            {"reference": reference_value, "report": local_value},
        )
    )
    gates.append(
        _gate(
            "metric.unit",
            reference_definition.get("unit") == METRIC_UNIT
            and local_definition.get("unit") == METRIC_UNIT,
            {
                "reference": reference_definition.get("unit"),
                "report": local_definition.get("unit"),
            },
        )
    )

    comparable = all(gate["ok"] for gate in gates)
    delta = None
    if _is_number(local_value) and _is_number(reference_value):
        delta = round(float(local_value) - float(reference_value), 6)
    metrics: dict[str, Any] = {
        METRIC_KEY: {
            "reference": reference_value if _is_number(reference_value) else None,
            "report": local_value if _is_number(local_value) else None,
            "delta": delta,
            "unit": METRIC_UNIT,
            "comparable": comparable,
        }
    }
    return {
        "comparison_kind": "external_reference",
        "strict": False,
        "comparable": comparable,
        "source": reference["source"],
        "supporting_sources": reference["supporting_sources"],
        "retrieved": reference["retrieved"],
        "model": {
            "reference": reference["model"],
            "report_id": model.get("id"),
            "report_lineage": lineage,
        },
        "metric_definition": reference_definition,
        "gates": gates,
        "metrics": metrics,
        "not_compared": [
            name for name in (reference.get("benchmarks") or {}) if name != METRIC_KEY
        ],
    }


def summary_external_markdown(comparison: dict[str, Any]) -> str:
    metric = (comparison.get("metrics") or {}).get(METRIC_KEY) or {}
    return "\n".join(
        [
            "# External reference comparison",
            "",
            f"- Kind: `{comparison.get('comparison_kind')}`",
            f"- Strict: `{comparison.get('strict')}`",
            f"- Comparable: `{comparison.get('comparable')}`",
            f"- Source: `{comparison.get('source', {}).get('url')}`",
            f"- Reference {METRIC_KEY}: `{metric.get('reference')}`",
            f"- Report {METRIC_KEY}: `{metric.get('report')}`",
            f"- Delta: `{metric.get('delta')}`",
            f"- Unit: `{metric.get('unit')}`",
            "",
        ]
    )
