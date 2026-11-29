"""Command line entry point for the pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import corpus, splits
from .protocol import Protocol


def _episodes_for_split(corpus_root: str, split_path: str, name: str):
    all_episodes = corpus.load_corpus(corpus_root)
    payload = splits.load(split_path)
    return splits.episodes_for(all_episodes, payload, name)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mbft")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("splits")
    p.add_argument("--corpus", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--eval-count", type=int, default=8)
    p.add_argument("--val-count", type=int, default=4)

    p = sub.add_parser("cpt")
    p.add_argument("--corpus", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--protocol", help="protocol YAML, defaults to built-in")
    p.add_argument("--tokenizer", help="local tokenizer directory")

    p = sub.add_parser("sft")
    p.add_argument("--corpus", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--protocol", help="protocol YAML, defaults to built-in")
    p.add_argument("--tokenizer", help="local tokenizer directory")
    p.add_argument("--annotations", help="explicit annotation sidecar JSONL")

    p = sub.add_parser("eval")
    p.add_argument("--model", required=True)
    p.add_argument("--arm", default="model")
    p.add_argument("--fixtures", default="fixtures")
    p.add_argument("--tools", help="tools JSON, defaults to fixtures/tools.json")
    p.add_argument("--protocol", help="protocol YAML, defaults to built-in")
    p.add_argument("--system", help="system prompt text file")
    p.add_argument("--out", required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--eval-config", help="evaluation config YAML")

    p = sub.add_parser("compare")
    p.add_argument("--base", required=True)
    p.add_argument("--trained", required=True)

    for name in ("train-cpt", "train-sft"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)

    p = sub.add_parser("verify-run")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--eval-report")
    p.add_argument("--base-report")

    p = sub.add_parser("select")
    p.add_argument("--candidates", required=True, help="JSON list of candidate records")
    p.add_argument("--config", required=True)

    args = parser.parse_args(argv)

    if args.command == "splits":
        payload = splits.build(
            corpus.load_corpus(args.corpus),
            seed=args.seed,
            eval_count=args.eval_count,
            val_count=args.val_count,
        )
        path = splits.write(Path(args.out) / "splits.json", payload)
        print(json.dumps({"splits": str(path), "split_hash": payload["split_hash"]}))
        return 0

    if args.command in ("cpt", "sft"):
        from .data_cpt import build as build_cpt
        from .data_sft import build as build_sft
        from .protocol import ChatTokenizer

        protocol = Protocol.from_yaml(args.protocol) if args.protocol else Protocol()
        tokenizer = ChatTokenizer(args.tokenizer or protocol.model_id)
        episodes = _episodes_for_split(args.corpus, args.split, "train")
        builder = build_cpt if args.command == "cpt" else build_sft
        if args.command == "sft" and getattr(args, "annotations", None):
            from .data_annotations import load as load_annotations

            manifest = builder(
                episodes,
                protocol,
                tokenizer,
                args.out,
                annotations=load_annotations(args.annotations),
            )
        else:
            manifest = builder(episodes, protocol, tokenizer, args.out)
        print(json.dumps({"pipeline": args.command, "rows": manifest["rows"]}))
        return 0

    if args.command == "eval":
        from .eval_run import (
            StubModel,
            TransformersModel,
            load_fixtures,
            run,
            write_report,
        )

        protocol = Protocol.from_yaml(args.protocol) if args.protocol else Protocol()
        fixture_root = Path(args.fixtures)
        tools_path = Path(args.tools) if args.tools else fixture_root / "tools.json"
        tools = json.loads(tools_path.read_text(encoding="utf-8")) if tools_path.is_file() else []
        fixtures = load_fixtures(fixture_root)
        if args.system:
            system = Path(args.system).read_text(encoding="utf-8")
        else:
            system = (
                "You are a careful coding assistant. Use the available tools "
                "to inspect the workspace before answering."
            )
        coding_config = None
        if args.eval_config:
            import yaml

            loaded = yaml.safe_load(Path(args.eval_config).read_text(encoding="utf-8")) or {}
            coding_config = loaded.get("evaluation") or loaded
            decisive = coding_config.get("decisive_parser")
            if decisive:
                values = protocol.to_dict()
                values["parser_mode"] = decisive
                protocol = Protocol.from_dict(values)
        model = StubModel() if args.dry_run else TransformersModel(args.model, protocol)
        report = run(
            model,
            protocol,
            fixtures,
            tools,
            arm=args.arm,
            system=system,
            coding_config=coding_config,
        )
        path = write_report(Path(args.out) / "report.json", report)
        print(json.dumps({"report": str(path), "protocol_hash": protocol.hash()}))
        return 0

    if args.command == "compare":
        from .eval_run import compare

        base = json.loads(Path(args.base).read_text(encoding="utf-8"))
        trained = json.loads(Path(args.trained).read_text(encoding="utf-8"))
        print(json.dumps(compare(base, trained), indent=2))
        return 0

    if args.command == "train-cpt":
        from .train_cpt import main as train

        return train(["--config", args.config])

    if args.command == "train-sft":
        from .train_sft import main as train

        return train(["--config", args.config])

    if args.command == "verify-run":
        import yaml

        from .checkpoint import load_report, merge_adapter, run_postchecks

        config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
        evaluation = config.get("evaluation") or {}
        base_path = args.base_report or evaluation.get("base_report")
        base_report = (
            load_report(base_path) if base_path and Path(base_path).is_file() else None
        )
        eval_report = (
            load_report(args.eval_report)
            if args.eval_report and Path(args.eval_report).is_file()
            else None
        )
        checkpoint_dir = Path(args.checkpoint)
        adapter = checkpoint_dir / "adapter"
        if not adapter.is_dir() and checkpoint_dir.name == "adapter":
            adapter = checkpoint_dir
        merge_fn = (
            merge_adapter
            if evaluation.get("merge_adapter") and adapter.is_dir()
            else None
        )
        record = run_postchecks(
            checkpoint_dir,
            config,
            eval_report=eval_report,
            base_report=base_report,
            adapter_dir=adapter,
            merge_fn=merge_fn,
        )
        print(json.dumps(record, indent=2))
        return 0 if record["ok"] else 1

    if args.command == "select":
        import yaml

        from .checkpoint import load_report, select_checkpoint

        config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
        raw = json.loads(Path(args.candidates).read_text(encoding="utf-8"))
        candidates = []
        for candidate in raw:
            row = dict(candidate)
            report_path = row.get("eval_report")
            if isinstance(report_path, str) and Path(report_path).is_file():
                row["eval_report"] = load_report(report_path)
            candidates.append(row)
        print(json.dumps(select_checkpoint(candidates, config.get("evaluation") or {}), indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
