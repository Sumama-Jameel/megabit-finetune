"""Continued pretraining entry point.

Only assistant tokens in a CPT row are supervised: system, user and tool
result tokens are context and carry the -100 label. Long transcripts keep the
system block and the most recent whole turns, never a split turn. Checkpoints
are verified after save,
the merged model is compared against the unmerged adapter, and general
capability is checked separately. Checkpoint selection never uses training
loss alone.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .checkpoint import load_report, run_postchecks, save_run_config, sha256_file


def load_config(path: str | Path) -> dict[str, Any]:
    import yaml

    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = data.pop("base", None)
    if base:
        parent = yaml.safe_load((path.parent / base).read_text(encoding="utf-8")) or {}
        for key, value in data.items():
            if isinstance(value, dict) and isinstance(parent.get(key), dict):
                parent[key].update(value)
            else:
                parent[key] = value
        return parent
    return data


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", help="CPT train.jsonl, defaults to config data.cpt")
    ap.add_argument("--out", help="output dir, defaults to config training.out")
    ap.add_argument("--eval-report", help="evaluation report for the trained arm")
    args = ap.parse_args(argv)

    config = load_config(args.config)
    data_path = Path(args.data or config["data"]["cpt"])
    out = Path(args.out or config["training"]["out"])
    out.mkdir(parents=True, exist_ok=True)

    hashes = {
        "config": sha256_file(args.config),
        "data": sha256_file(data_path),
        "manifest": sha256_file(data_path.with_name("manifest.json")),
    }

    from .checkpoint import data_seq_len_stats

    seq_stats = data_seq_len_stats(data_path)

    import torch
    from torch.utils.data import Dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    class Rows(Dataset):
        def __init__(self, path: Path) -> None:
            self.rows = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, i: int) -> dict:
            row = self.rows[i]
            return {
                "input_ids": row["input_ids"],
                "labels": row["labels"],
            }

    def collate(batch: list[dict]) -> dict:
        pad = tokenizer.pad_token_id or tokenizer.eos_token_id
        width = max(len(row["input_ids"]) for row in batch)
        ids = [row["input_ids"] + [pad] * (width - len(row["input_ids"])) for row in batch]
        labels = [row["labels"] + [-100] * (width - len(row["labels"])) for row in batch]
        return {
            "input_ids": torch.tensor(ids),
            "attention_mask": torch.tensor([[1] * len(r["input_ids"]) for r in batch]),
            "labels": torch.tensor(labels),
        }

    from .model_loader import (
        resolve_attn_with_reason,
        resolve_device,
        resolve_dtype_with_reason,
    )

    model_cfg = config.get("model") or {}
    revision = model_cfg.get("revision")
    trust_remote_code = bool(model_cfg.get("trust_remote_code", False))
    local_files_only = bool(model_cfg.get("local_files_only", False))
    dtype, dtype_reason = resolve_dtype_with_reason(torch, str(model_cfg.get("dtype", "auto")))
    attn, attn_reason = resolve_attn_with_reason(torch, str(model_cfg.get("attn", "auto")))
    device = resolve_device(torch, str(model_cfg.get("device", "auto")))
    training = config["training"]
    gradient_checkpointing = bool(training.get("gradient_checkpointing", True))
    decisions = {
        "dtype_requested": str(model_cfg.get("dtype", "auto")),
        "dtype_resolved": str(dtype).replace("torch.", ""),
        "dtype_downgrade_reason": dtype_reason,
        "attn_requested": str(model_cfg.get("attn", "auto")),
        "attn_resolved": attn,
        "attn_downgrade_reason": attn_reason,
        "gradient_checkpointing": gradient_checkpointing,
        "optimizer": "adamw_torch",
        "optimizer_state_dtype": "float32",
        "batch_size": int(training["batch_size"]),
        "gradient_accumulation": int(training["gradient_accumulation"]),
        "sequence_length": seq_stats,
        "training_runtime_verified": False,
        "notes": "Facts only. Training-time behavior was not run in this environment.",
    }
    save_run_config(out, config, hashes, decisions=decisions)
    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["id"],
        revision=revision,
        trust_remote_code=trust_remote_code,
        local_files_only=local_files_only,
    )
    model: Any = AutoModelForCausalLM.from_pretrained(
        model_cfg["id"],
        revision=revision,
        torch_dtype=dtype,
        attn_implementation=attn,
        trust_remote_code=trust_remote_code,
        local_files_only=local_files_only,
    )
    model.to(device)
    training = config["training"]
    args_obj = TrainingArguments(
        output_dir=str(out),
        learning_rate=float(training["learning_rate"]),
        num_train_epochs=int(training["epochs"]),
        per_device_train_batch_size=int(training["batch_size"]),
        gradient_accumulation_steps=int(training["gradient_accumulation"]),
        seed=int(training["seed"]),
        max_grad_norm=float(training["max_grad_norm"]),
        save_strategy=training["save_strategy"],
        logging_steps=int(training["logging_steps"]),
        report_to=[],
        bf16=dtype == torch.bfloat16,
        fp16=dtype == torch.float16,
        gradient_checkpointing=gradient_checkpointing,
    )
    trainer = Trainer(
        model=model,
        args=args_obj,
        train_dataset=Rows(data_path),
        data_collator=collate,
    )
    trainer.train()
    trainer.save_model(str(out / "final"))
    from .checkpoint import write_checkpoint_manifest

    write_checkpoint_manifest(out / "final", out / "checkpoint_manifest.json")

    evaluation = config.get("evaluation") or {}
    base_path = evaluation.get("base_report")
    base_report = load_report(base_path) if base_path and Path(base_path).is_file() else None
    eval_report = (
        load_report(args.eval_report)
        if args.eval_report and Path(args.eval_report).is_file()
        else None
    )
    verification = run_postchecks(
        out / "final",
        config,
        eval_report=eval_report,
        base_report=base_report,
        checkpoint_manifest=out / "checkpoint_manifest.json",
        allow_pending=eval_report is None,
    )
    print(json.dumps(
        {"status": "complete", "checkpoint": "final", "verification": verification},
        indent=2,
    ))
    return verification["ok"] and 0 or 1


if __name__ == "__main__":
    raise SystemExit(main())
