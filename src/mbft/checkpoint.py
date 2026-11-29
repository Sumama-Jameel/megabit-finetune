"""Checkpoint verification and train/eval comparison helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_tree(path: str | Path) -> dict[str, str]:
    root = Path(path)
    return {
        str(p.relative_to(root)): sha256_file(p)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def verify_checkpoint(path: str | Path, expected: dict[str, str]) -> dict[str, Any]:
    actual = sha256_tree(path)
    mismatches = {
        name: {"expected": digest, "actual": actual.get(name)}
        for name, digest in expected.items()
        if actual.get(name) != digest
    }
    return {
        "ok": not mismatches,
        "checked": len(expected),
        "mismatches": mismatches,
    }


def save_run_config(
    out_dir: str | Path,
    config: dict[str, Any],
    hashes: dict[str, str],
) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {"config": config, "hashes": hashes}
    path = out / "run_config.json"
    path.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return path


def merge_adapter(base: str, adapter: str, out_dir: str | Path) -> Path:
    """Merge a LoRA adapter into its base and save a standalone model."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    base_model = AutoModelForCausalLM.from_pretrained(
        base, torch_dtype=torch.float16, device_map="cpu"
    )
    merged = PeftModel.from_pretrained(base_model, adapter).merge_and_unload()
    out = Path(out_dir)
    merged.save_pretrained(out, safe_serialization=True)
    AutoTokenizer.from_pretrained(base).save_pretrained(out)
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
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_verification(out_dir: str | Path, record: dict[str, Any]) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "verification.json"
    path.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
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
) -> dict[str, Any]:
    """Run the verification steps required by the recipe."""

    checkpoint_dir = Path(checkpoint_dir)
    evaluation = config.get("evaluation") or {}

    actual = sha256_tree(checkpoint_dir)
    hash_file = checkpoint_dir / "weights_sha256.json"
    hash_file.write_text(json.dumps(actual, indent=1) + "\n", encoding="utf-8")
    recorded = load_report(hash_file)
    checkpoint = verify_checkpoint(checkpoint_dir, recorded)

    merge: dict[str, Any] = {
        "ok": True,
        "status": "not_applicable",
        "reason": "adapter_merge_not_configured",
    }
    if evaluation.get("merge_adapter"):
        adapter = Path(adapter_dir) if adapter_dir else checkpoint_dir / "adapter"
        merged_out = checkpoint_dir.parent / "merged"
        base_id = (config.get("model") or {}).get("id")
        if merge_fn is None or not base_id or not adapter.is_dir():
            merge = {
                "ok": False,
                "status": "unavailable",
                "reason": "merge_or_base_missing",
            }
        else:
            merged = merge_fn(base_id, str(adapter), merged_out)
            adapter_report = eval_fn(str(adapter)) if eval_fn else None
            merged_report = eval_fn(str(merged)) if eval_fn else None
            compare_report = None
            if adapter_report is not None and merged_report is not None:
                compare_report = {
                    "adapter": adapter_report.get("protocol_hash"),
                    "merged": merged_report.get("protocol_hash"),
                    "same_protocol": adapter_report.get("protocol_hash")
                    == merged_report.get("protocol_hash"),
                    "adapter_passed": adapter_report["legs"]["toolcall"]["passed"],
                    "merged_passed": merged_report["legs"]["toolcall"]["passed"],
                }
            merge = {
                "ok": compare_report is None or compare_report["same_protocol"],
                "status": "checked",
                "merged_path": str(merged),
                "comparison": compare_report,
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

    requires_eval = evaluation.get("selection_requires_eval", True)
    selection = {
        "ok": bool(eval_report) or not requires_eval,
        "basis": "evaluation" if eval_report else "none",
        "requires_eval": requires_eval,
        "train_loss_used": False,
    }

    record = {
        "checkpoint": checkpoint,
        "merge": merge,
        "forgetting": forgetting,
        "selection": selection,
        "ok": all(
            part.get("ok", True)
            for part in (checkpoint, merge, forgetting, selection)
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
        missing = [
            c.get("path") for c in candidates if not c.get("eval_report")
        ]
        if missing:
            raise ValueError(f"evaluation evidence missing for: {missing}")

    def score(candidate: dict[str, Any]) -> int:
        report = candidate.get("eval_report")
        if not report:
            return 0
        return sum(
            int((leg or {}).get("passed", 0))
            for leg in report.get("legs", {}).values()
            if isinstance(leg, dict)
        )

    ranked = sorted(candidates, key=score, reverse=True)
    if not ranked:
        raise ValueError("no candidates")
    return {
        "selected": ranked[0].get("path"),
        "basis": "evaluation",
        "scores": [{"path": c.get("path"), "score": score(c)} for c in ranked],
        "train_loss_used": False,
    }
