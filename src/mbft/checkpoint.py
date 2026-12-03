"""Checkpoint verification and train/eval comparison helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .errors import IntegrityError
from .hashing import sha256_file, sha256_tree, tree_digest
from .report import comparable, validate_report
from .report import read_report as _read_report


def verify_checkpoint(path: str | Path, expected: dict[str, str]) -> dict[str, Any]:
    actual = sha256_tree(path)
    mismatches = {
        name: {"expected": digest, "actual": actual.get(name)}
        for name, digest in expected.items()
        if actual.get(name) != digest
    }
    extras = sorted(set(actual) - set(expected))
    return {
        "ok": not mismatches and not extras,
        "checked": len(expected),
        "mismatches": mismatches,
        "extras": extras,
    }


def write_checkpoint_manifest(
    checkpoint_dir: str | Path, out_path: str | Path | None = None
) -> dict[str, Any]:
    checkpoint = Path(checkpoint_dir)
    tree = sha256_tree(checkpoint)
    payload = {
        "schema_version": 1,
        "checkpoint": str(checkpoint),
        "files": tree,
        "tree_hash": tree_digest(tree),
    }
    target = Path(out_path) if out_path else checkpoint.parent / "checkpoint_manifest.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(target)
    return payload


def verify_checkpoint_manifest(
    checkpoint_dir: str | Path, manifest_path: str | Path
) -> dict[str, Any]:
    checkpoint = Path(checkpoint_dir)
    manifest = Path(manifest_path)
    if not manifest.is_file():
        return {
            "ok": False,
            "checked": 0,
            "mismatches": {},
            "extras": [],
            "error": f"manifest not found: {manifest}",
        }
    try:
        payload = json.loads(manifest.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "ok": False,
            "checked": 0,
            "mismatches": {},
            "extras": [],
            "error": f"cannot parse manifest: {exc}",
        }
    if not isinstance(payload, dict):
        return {
            "ok": False,
            "checked": 0,
            "mismatches": {},
            "extras": [],
            "error": "manifest root must be an object",
        }
    expected = payload.get("files") or {}
    if not isinstance(expected, dict) or not all(
        isinstance(key, str) and isinstance(value, str) for key, value in expected.items()
    ):
        return {
            "ok": False,
            "checked": 0,
            "mismatches": {},
            "extras": [],
            "error": "manifest files must map names to digests",
        }
    result = verify_checkpoint(checkpoint, expected)
    result["manifest"] = str(manifest)
    result["tree_hash"] = tree_digest(expected)
    result["manifest_hash"] = sha256_file(manifest)
    return result


def data_seq_len_stats(path: str | Path) -> dict[str, Any]:
    lengths: list[int] = []
    for line in Path(path).read_text(encoding="utf-8").split("\n"):
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if "input_ids" in row:
            lengths.append(len(row["input_ids"]))
    lengths.sort()
    n = len(lengths)
    if n == 0:
        return {"rows": 0, "median": 0, "min": 0, "max": 0}
    mid = n // 2
    median: int | float = lengths[mid] if n % 2 else (lengths[mid - 1] + lengths[mid]) / 2
    return {"rows": n, "median": median, "min": lengths[0], "max": lengths[-1]}


def save_run_config(
    out_dir: str | Path,
    config: dict[str, Any],
    hashes: dict[str, str],
    decisions: dict[str, Any] | None = None,
) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {"config": config, "hashes": hashes}
    if decisions is not None:
        payload["decisions"] = decisions
    path = out / "run_config.json"
    path.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return path


def merge_adapter(
    base: str,
    adapter: str,
    out_dir: str | Path,
    *,
    dtype: str = "auto",
    device: str = "cpu",
    revision: str | None = None,
    trust_remote_code: bool = False,
    local_files_only: bool = False,
) -> Path:
    """Merge a LoRA adapter into its base and save a standalone model."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .model_loader import (
        adapter_metadata,
        resolve_device,
        resolve_dtype_with_reason,
    )

    adapter_metadata(adapter, base)
    torch_dtype, _dtype_reason = resolve_dtype_with_reason(torch, dtype)
    device = resolve_device(torch, device)

    kwargs: dict[str, Any] = {
        "torch_dtype": torch_dtype,
        "trust_remote_code": trust_remote_code,
        "local_files_only": local_files_only,
    }
    if revision:
        kwargs["revision"] = revision
    base_model: Any = AutoModelForCausalLM.from_pretrained(base, **kwargs)
    base_model.to(device)
    base_model.eval()
    merged = PeftModel.from_pretrained(base_model, adapter).merge_and_unload()
    merged.eval()
    out = Path(out_dir)
    merged.save_pretrained(out, safe_serialization=True)
    AutoTokenizer.from_pretrained(
        base,
        revision=revision,
        trust_remote_code=trust_remote_code,
        local_files_only=local_files_only,
    ).save_pretrained(out)
    return out


def forgetting_check(
    base_report: dict[str, Any],
    trained_report: dict[str, Any],
    legs: list[str],
    max_drop: int,
) -> dict[str, Any]:
    """Check that general-capability legs did not regress beyond a bound."""
    drops = {}
    for leg in legs:
        b = base_report["legs"].get(leg, {}).get("passed", 0)
        t = trained_report["legs"].get(leg, {}).get("passed", 0)
        drops[leg] = {"base": b, "trained": t, "drop": b - t}
    worst = max((v["drop"] for v in drops.values()), default=0)
    return {
        "ok": worst <= max_drop,
        "max_drop": max_drop,
        "worst_drop": worst,
        "legs": drops,
    }


def load_report(path: str | Path) -> dict[str, Any]:
    return _read_report(path)


def write_verification(out_dir: str | Path, record: dict[str, Any]) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "verification.json"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def run_postchecks(
    checkpoint_dir: str | Path,
    config: dict[str, Any],
    *,
    eval_report: dict[str, Any] | None = None,
    base_report: dict[str, Any] | None = None,
    adapter_dir: str | Path | None = None,
    merge_fn=None,
    eval_fn=None,
    checkpoint_manifest: str | Path | None = None,
    allow_pending: bool = False,
) -> dict[str, Any]:
    """Run the verification steps required by the recipe."""

    checkpoint_dir = Path(checkpoint_dir)
    evaluation = config.get("evaluation") or {}

    if checkpoint_manifest:
        checkpoint = verify_checkpoint_manifest(checkpoint_dir, checkpoint_manifest)
    else:
        checkpoint = {
            "ok": False,
            "checked": 0,
            "mismatches": {},
            "extras": [],
            "error": "external checkpoint manifest is required",
        }

    evidence: dict[str, Any] = {"ok": True, "status": "none"}
    provided = {"base_report": base_report, "eval_report": eval_report}
    for name, candidate in provided.items():
        if candidate is None:
            continue
        try:
            validate_report(candidate)
            if candidate.get("mode") != "real":
                raise IntegrityError(f"{name} must be a real report")
        except Exception as exc:
            evidence = {
                "ok": False,
                "status": "invalid",
                "name": name,
                "error": str(exc),
            }
            break

    merge: dict[str, Any] = {
        "ok": True,
        "status": "not_applicable",
        "reason": "adapter_merge_not_configured",
    }
    if evaluation.get("merge_adapter"):
        adapter = Path(adapter_dir) if adapter_dir else checkpoint_dir / "adapter"
        merged_out = checkpoint_dir.parent / "merged"
        base_id = (config.get("model") or {}).get("id")
        if merge_fn is None or eval_fn is None or not base_id or not adapter.is_dir():
            merge = {
                "ok": False,
                "status": "unavailable",
                "reason": "merge_eval_or_base_missing",
            }
        else:
            try:
                merged = merge_fn(base_id, str(adapter), merged_out)
                adapter_report = eval_fn(str(adapter))
                merged_report = eval_fn(str(merged))
                same_protocol = (
                    adapter_report.get("protocol_hash") == merged_report.get("protocol_hash")
                )
                adapter_passed = int(
                    (adapter_report.get("legs") or {}).get("toolcall", {}).get("passed", 0)
                )
                merged_passed = int(
                    (merged_report.get("legs") or {}).get("toolcall", {}).get("passed", 0)
                )
                tolerance = int(evaluation.get("merge_tolerance", 2))
                delta = abs(adapter_passed - merged_passed)
                merge = {
                    "ok": same_protocol and delta <= tolerance,
                    "status": "checked",
                    "merged_path": str(merged),
                    "comparison": {
                        "same_protocol": same_protocol,
                        "adapter_passed": adapter_passed,
                        "merged_passed": merged_passed,
                        "delta": delta,
                        "tolerance": tolerance,
                    },
                }
            except Exception as exc:
                merge = {
                    "ok": False,
                    "status": "error",
                    "reason": str(exc),
                }

    forgetting: dict[str, Any] = {
        "ok": True,
        "status": "not_applicable",
        "reason": "no_base_or_trained_report",
    }
    if base_report and eval_report:
        forgetting = forgetting_check(
            base_report,
            eval_report,
            list(evaluation.get("general_legs") or []),
            int(evaluation.get("forgetting_tolerance") or 0),
        )
        forgetting["status"] = "checked"

    requires_eval = bool(evaluation.get("selection_requires_eval", True))
    if not eval_report and allow_pending:
        selection = {
            "ok": True,
            "status": "pending",
            "basis": "none",
            "requires_eval": requires_eval,
            "train_loss_used": False,
        }
    else:
        selection = {
            "ok": bool(eval_report) or not requires_eval,
            "status": "checked" if eval_report else "none",
            "basis": "evaluation" if eval_report else "none",
            "requires_eval": requires_eval,
            "train_loss_used": False,
        }

    record = {
        "checkpoint": checkpoint,
        "evidence": evidence,
        "merge": merge,
        "forgetting": forgetting,
        "selection": selection,
        "ok": all(
            part.get("ok", True)
            for part in (checkpoint, evidence, merge, forgetting, selection)
        ),
    }
    write_verification(checkpoint_dir.parent, record)
    return record


def select_checkpoint(
    candidates: list[dict[str, Any]], rule: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Choose a checkpoint using evaluation evidence, never training loss."""

    rule = rule or {}
    if rule.get("selection_requires_eval", True):
        missing = [c.get("path") for c in candidates if not c.get("eval_report")]
        if missing:
            raise ValueError(f"evaluation evidence missing for: {missing}")

    for candidate in candidates:
        report = candidate.get("eval_report")
        if isinstance(report, str):
            raise ValueError(f"eval report path was not loaded: {report}")
        if not isinstance(report, dict):
            raise ValueError("selection requires evaluation reports")
        validate_report(report)
        if report.get("mode") != "real":
            raise ValueError("selection requires real reports")

    reference = candidates[0]["eval_report"]
    for candidate in candidates[1:]:
        if not comparable(reference, candidate["eval_report"]):
            raise ValueError(f"candidate {candidate.get('path')} is not comparable")

    def score(candidate: dict[str, Any]) -> float:
        report = candidate.get("eval_report") or {}
        legs = report.get("legs") or {}
        values: list[float] = []
        for leg in legs.values():
            if not isinstance(leg, dict):
                continue
            total = int(leg.get("total") or 0)
            if total <= 0:
                continue
            values.append(int(leg.get("passed") or 0) / total)
        for result in ((report.get("benchmarks") or {}).get("results") or {}).values():
            total = int((result or {}).get("total") or 0)
            if total > 0:
                values.append(int((result or {}).get("passed") or 0) / total)
        return round(sum(values) / len(values), 6) if values else 0.0

    ranked = sorted(candidates, key=score, reverse=True)
    if not ranked:
        raise ValueError("no candidates")
    return {
        "selected": ranked[0].get("path"),
        "basis": "evaluation_normalized",
        "scores": [{"path": c.get("path"), "score": score(c)} for c in ranked],
        "train_loss_used": False,
    }
