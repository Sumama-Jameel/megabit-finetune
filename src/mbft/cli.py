"""Command line entry point for the pipeline."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import corpus, leakage, splits
from .config import load_eval_config
from .errors import MBFTError
from .fixtures import fixture_metadata, tools_metadata, verify_fixtures, write_manifest
from .protocol import Protocol
from .report import read_report, summary_markdown, write_report

REPO_ROOT = Path(__file__).resolve().parents[2]


def _episodes_for_split(corpus_root: str, split_path: str, name: str):
    all_episodes = corpus.load_corpus(corpus_root)
    payload = splits.load(split_path)
    return splits.episodes_for(all_episodes, payload, name)


def _leakage_fixtures() -> Any:
    try:
        target = REPO_ROOT / "fixtures"
        if target.exists():
            return _load_fixture_bundle(target)
    except Exception:
        return None
    return None


def _run_leakage_audit(
    episodes: list,
    payload: dict[str, Any],
    fixtures: Any,
    audit_path: Path,
) -> bool:
    result = leakage.audit(episodes, payload, fixtures)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    leakage.write(result, audit_path)
    return bool(result["ok"])


def _load_fixture_bundle(path: str | Path) -> dict:
    root = Path(path)
    if root.is_file():
        return json.loads(root.read_text(encoding="utf-8"))
    bundle: dict = {}
    # JSONL fixture legs (real cases), not just *.json manifests
    for item in sorted(root.glob("*.jsonl")):
        cases = []
        for line in item.read_text(encoding="utf-8").split("\n"):
            if line.strip():
                cases.append(json.loads(line))
        bundle[item.stem] = cases
    for item in sorted(root.glob("*.json")):
        if item.name in {"tools.json", "MANIFEST.json"}:
            continue
        payload = json.loads(item.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            bundle.update(payload)
    return bundle


def _load_tools(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.is_file():
        return []
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise MBFTError(f"cannot parse tools schema {p}: {exc}") from exc
    if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
        raise MBFTError(f"tools schema {p} must be a list of objects")
    return payload


def _eval(args: argparse.Namespace) -> int:
    from .doctor import run_doctor
    from .eval_run import DEFAULT_SYSTEM, StubModel, TransformersModel, load_fixtures, run
    from .provenance import environment

    config = load_eval_config(
        args.eval_config,
        {
            "sandbox": args.sandbox,
            "allow_unsafe_execution": True if args.allow_unsafe_execution else None,
            "max_cases": args.max_cases,
        },
    )
    if args.skip_benchmarks:
        for settings in (config.get("benchmarks") or {}).values():
            settings["enabled"] = False
    mode = "smoke" if args.smoke else "real"
    if mode == "real" and not args.model:
        raise MBFTError("--model is required for real evaluation")
    fixture_root = Path(args.fixtures)
    tools_path = Path(args.tools) if args.tools else fixture_root / "tools.json"
    meta = fixture_metadata(fixture_root, tools_path)
    if mode == "real" and config.get("require_manifest") and not meta["verified"]:
        raise MBFTError(
            "fixture manifest is missing or invalid: " + "; ".join(meta["errors"])
        )
    tools = _load_tools(tools_path)
    protocol = Protocol.from_yaml(args.protocol) if args.protocol else Protocol()
    decisive = config.get("decisive_parser")
    if decisive:
        values = protocol.to_dict()
        values["parser_mode"] = decisive
        protocol = Protocol.from_dict(values)
    if args.system:
        system = Path(args.system).read_text(encoding="utf-8")
    else:
        system = DEFAULT_SYSTEM
    model: Any
    base_model_id = args.base_model or args.model
    base_revision = args.base_revision
    if mode == "smoke":
        model = StubModel()
        model_meta = {
            "kind": "smoke",
            "id": "stub",
            "revision": None,
            "adapter": None,
            "dtype": None,
            "device": "cpu",
            "lineage": {"base_id": "stub", "base_revision": None},
        }
    else:
        doctor = run_doctor(
            target="eval",
            fixtures=fixture_root,
            tools=tools_path,
            needs_adapter=bool(args.adapter),
            require_gpu=args.device != "cpu",
            require_manifest=bool(config.get("require_manifest")),
        )
        if not doctor["ok"]:
            raise MBFTError(f"real evaluation preflight failed: {doctor['failures']}")
        model = TransformersModel(
            args.model,
            protocol,
            revision=args.revision,
            adapter_path=args.adapter,
            dtype=args.dtype,
            device=args.device,
            trust_remote_code=args.trust_remote_code,
            local_files_only=args.local_files_only,
            base_model_id=base_model_id,
            base_revision=base_revision,
        )
        model_meta = model.metadata
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    benchmark_model_path = None
    if mode == "real":
        enabled = [
            name
            for name, settings in (config.get("benchmarks") or {}).items()
            if settings.get("enabled")
        ]
        if enabled:
            if args.benchmark_model:
                benchmark_model_path = args.benchmark_model
            elif args.adapter:
                from .checkpoint import merge_adapter

                merged = merge_adapter(
                    args.model,
                    args.adapter,
                    out / "merged",
                    dtype=args.dtype,
                    device="cpu" if args.device == "cpu" else args.device,
                    revision=args.revision,
                    trust_remote_code=args.trust_remote_code,
                    local_files_only=args.local_files_only,
                )
                benchmark_model_path = str(merged)
            else:
                benchmark_model_path = args.model
    report = run(
        model,
        protocol,
        load_fixtures(fixture_root),
        tools,
        arm=args.arm,
        system=system,
        mode=mode,
        model_meta=model_meta,
        fixtures_meta=meta,
        tools_meta=tools_metadata(tools_path),
        coding_config=config,
        benchmark_model_path=benchmark_model_path,
        out_dir=out / "benchmarks",
        sandbox=str(config.get("sandbox")),
        allow_unsafe=bool(config.get("allow_unsafe_execution")),
        max_cases=config.get("max_cases"),
    )
    report["environment"] = environment(REPO_ROOT)
    path = write_report(out / "report.json", report)
    (out / "summary.md").write_text(summary_markdown(report) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "report": str(path),
                "mode": mode,
                "arm": args.arm,
                "report_hash": report.get("run_id"),
            }
        )
    )
    return 0


def _compare(args: argparse.Namespace) -> int:
    from .eval_run import compare

    base = read_report(args.base)
    trained = read_report(args.trained)
    result = compare(base, trained)
    if args.out:
        target = Path(args.out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        target.with_name("summary.md").write_text(
            summary_markdown(trained, result) + "\n", encoding="utf-8"
        )
    print(json.dumps(result, indent=2))
    return 0


def _compare_reference(args: argparse.Namespace) -> int:
    from .reference import compare_external, load_reference, summary_external_markdown
    from .report import read_report

    reference = load_reference(args.reference)
    report = read_report(args.report)
    result = compare_external(reference, report)
    if args.out:
        target = Path(args.out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        target.with_name("summary.md").write_text(
            summary_external_markdown(result), encoding="utf-8"
        )
    print(json.dumps(result, indent=2))
    return 0 if result["comparable"] else 1


def _reference(args: argparse.Namespace) -> int:
    from .reference import load_reference

    reference = load_reference(args.reference)
    print(
        json.dumps(
            {
                "ok": True,
                "reference": args.reference,
                "kind": reference.get("kind"),
                "model": reference.get("model"),
                "source": reference.get("source"),
            },
            indent=2,
        )
    )
    return 0


def _verify_run(args: argparse.Namespace) -> int:
    import yaml

    from .checkpoint import load_report, run_postchecks
    from .eval_run import DEFAULT_SYSTEM, evaluate_path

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
    model_cfg = config.get("model") or {}
    base_id = model_cfg.get("id")
    protocol = Protocol.from_dict(config.get("protocol") or {})
    fixture_root = Path(args.fixtures)
    tools_path = Path(args.tools) if args.tools else fixture_root / "tools.json"
    tools = _load_tools(tools_path)
    lineage_base = evaluation.get("base_model_id") or base_id
    lineage_revision = evaluation.get("base_model_revision")
    if lineage_revision is None and adapter.is_dir():
        lineage_revision = model_cfg.get("revision")

    def eval_checkpoint(path: str) -> dict:
        p = Path(path)
        is_adapter = (p / "adapter_config.json").is_file()
        return evaluate_path(
            base_id or path,
            protocol,
            fixture_root,
            tools,
            tools_path=tools_path,
            system=evaluation.get("system") or DEFAULT_SYSTEM,
            revision=model_cfg.get("revision"),
            adapter_path=str(p) if is_adapter else None,
            dtype=args.dtype,
            device=args.device,
            trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
            local_files_only=bool(model_cfg.get("local_files_only", False)),
            base_model_id=lineage_base,
            base_revision=lineage_revision,
        )

    def merge_with_settings(base: str, adapter_path: str, target: str | Path) -> Path:
        from .checkpoint import merge_adapter

        return merge_adapter(
            base,
            adapter_path,
            target,
            dtype=args.dtype,
            device=args.device,
            revision=model_cfg.get("revision"),
            trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
            local_files_only=bool(model_cfg.get("local_files_only", False)),
        )

    merge_fn = merge_with_settings if evaluation.get("merge_adapter") and adapter.is_dir() else None
    manifest = (
        Path(args.checkpoint_manifest)
        if args.checkpoint_manifest
        else checkpoint_dir.parent / "checkpoint_manifest.json"
    )
    if not manifest.is_file():
        raise MBFTError(f"checkpoint manifest not found: {manifest}")
    record = run_postchecks(
        checkpoint_dir,
        config,
        eval_report=eval_report,
        base_report=base_report,
        adapter_dir=adapter,
        merge_fn=merge_fn,
        eval_fn=eval_checkpoint if evaluation.get("merge_adapter") else None,
        checkpoint_manifest=manifest,
    )
    print(json.dumps(record, indent=2))
    return 0 if record["ok"] else 1


def _fixtures(args: argparse.Namespace) -> int:
    if args.fixtures_command == "verify":
        meta = verify_fixtures(args.fixtures, args.tools)
        print(json.dumps({"ok": True, "manifest": meta["manifest"]["sha256"]}, indent=2))
        return 0
    if args.fixtures_command == "manifest":
        payload = write_manifest(args.fixtures, args.out)
        print(json.dumps({"ok": True, "files": len(payload["files"])}, indent=2))
        return 0
    if args.fixtures_command == "lint":
        from .fixtures import lint_fixtures

        result = lint_fixtures(args.fixtures, args.tools)
        print(json.dumps(result, indent=2))
        return 0 if result["ok"] else 1
    return 2


def _doctor(args: argparse.Namespace) -> int:
    from .doctor import run_doctor

    result = run_doctor(
        target=args.target,
        fixtures=args.fixtures,
        tools=Path(args.tools) if args.tools else Path(args.fixtures) / "tools.json",
        require_manifest=not args.no_manifest,
        config_path=args.config,
    )
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        for item in result["checks"]:
            print(f"{'PASS' if item['ok'] else 'FAIL'} {item['name']}")
    return 0 if result["ok"] else 1


def _benchmarks(args: argparse.Namespace) -> int:
    from .benchmarks.base import docker_image_digest

    config = load_eval_config(args.config)
    rows = []
    for name, settings in (config.get("benchmarks") or {}).items():
        if args.name and name != args.name:
            continue
        image = str(settings.get("docker_image") or "")
        if not image:
            raise MBFTError(f"benchmark {name} has no docker_image")
        subprocess.run(["docker", "pull", image], check=True)
        digest = docker_image_digest(image)
        rows.append({"name": name, "image": image, "image_digest": digest})
    print(json.dumps({"pinned": rows}, indent=2))
    return 0


def _train(name: str, args: argparse.Namespace) -> int:
    module = ".train_cpt" if name == "train-cpt" else ".train_sft"
    train = __import__(module, fromlist=["main"]).main
    argv = ["--config", args.config]
    for flag, value in (
        ("--data", args.data),
        ("--out", args.out),
        ("--eval-report", args.eval_report),
        ("--fixtures", args.fixtures),
        ("--tools", args.tools),
    ):
        if value:
            argv.extend([flag, value])
    return train(argv)


def _dispatch(args: argparse.Namespace) -> int:
    if args.command == "splits":
        episodes = corpus.load_corpus(args.corpus, corpus_contract=getattr(args, "corpus_contract", "auto"))
        payload = splits.build(
            episodes,
            seed=args.seed,
            eval_count=args.eval_count,
            val_count=args.val_count,
        )
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        audit_path = out_dir / "leakage.json"
        ok = _run_leakage_audit(episodes, payload, _leakage_fixtures(), audit_path)
        path = splits.write(out_dir / "splits.json", payload)
        if not ok:
            print(json.dumps({
                "splits": str(path), "split_hash": payload["split_hash"],
                "ok": False, "audit": str(audit_path),
            }))
            return 2
        print(json.dumps({
            "splits": str(path), "split_hash": payload["split_hash"],
            "ok": True, "audit": str(audit_path),
        }))
        return 0

    if args.command in ("cpt", "sft"):
        from .data_cpt import build as build_cpt
        from .data_sft import build as build_sft
        from .protocol import ChatTokenizer

        protocol = Protocol.from_yaml(args.protocol) if args.protocol else Protocol()
        all_episodes = corpus.load_corpus(args.corpus)
        split_payload = splits.load(args.split)
        split_path = Path(args.split)
        audit_path = split_path.parent / "leakage.json"
        if not _run_leakage_audit(
            all_episodes, split_payload, _leakage_fixtures(), audit_path
        ):
            print(json.dumps({
                "pipeline": args.command, "ok": False, "audit": str(audit_path),
            }))
            return 2
        episodes = splits.episodes_for(all_episodes, split_payload, "train")
        tokenizer = ChatTokenizer(args.tokenizer or protocol.model_id)
        if args.command == "sft":
            if getattr(args, "annotations", None):
                from .data_annotations import load as load_annotations

                manifest = build_sft(
                    episodes,
                    protocol,
                    tokenizer,
                    args.out,
                    annotations=load_annotations(args.annotations),
                )
            else:
                manifest = build_sft(episodes, protocol, tokenizer, args.out)
        else:
            manifest = build_cpt(episodes, protocol, tokenizer, args.out)
        print(json.dumps({"pipeline": args.command, "rows": manifest["rows"]}))
        return 0

    if args.command == "eval":
        return _eval(args)
    if args.command == "compare":
        return _compare(args)
    if args.command == "compare-reference":
        return _compare_reference(args)
    if args.command == "reference":
        return _reference(args)
    if args.command == "leakage":
        from . import leakage

        fixtures = _load_fixture_bundle(args.fixtures) if args.fixtures else None
        payload = leakage.audit(
            corpus.load_corpus(args.corpus), splits.load(args.splits), fixtures
        )
        out = leakage.write(payload, args.out) if args.out else None
        problems = payload["problems"]
        count = len(problems) if isinstance(problems, list) else 0
        print(
            json.dumps(
                {
                    "ok": payload["ok"],
                    "train_episodes": payload["train_episodes"],
                    "problems": count,
                    **({"report": str(out)} if out else {}),
                }
            )
        )
        return 0 if payload["ok"] else 2
    if args.command == "doctor":
        return _doctor(args)
    if args.command == "fixtures":
        return _fixtures(args)
    if args.command == "benchmarks":
        return _benchmarks(args)
    if args.command in ("train-cpt", "train-sft"):
        return _train(args.command, args)
    if args.command == "verify-run":
        return _verify_run(args)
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
        print(
            json.dumps(
                select_checkpoint(candidates, config.get("evaluation") or {}),
                indent=2,
            )
        )
        return 0
    return 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mbft")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("splits")
    p.add_argument("--corpus", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--eval-count", type=int, default=8)
    p.add_argument("--val-count", type=int, default=4)
    p.add_argument("--corpus-contract", default="auto",
                   help="auto | v3 (legacy labels) | v4 (tiered catalog); no silent downgrade")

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
    p.add_argument("--model")
    p.add_argument("--arm", default="model")
    p.add_argument("--fixtures", default="fixtures")
    p.add_argument("--tools", help="tools JSON, defaults to fixtures/tools.json")
    p.add_argument("--protocol", help="protocol YAML, defaults to built-in")
    p.add_argument("--system", help="system prompt text file")
    p.add_argument("--out", required=True)
    p.add_argument("--eval-config", default="configs/eval.yaml")
    p.add_argument("--smoke", action="store_true", help="wiring check only, never a score")
    p.add_argument("--adapter", help="PEFT adapter directory")
    p.add_argument("--base-model", help="original base id for a full merged model")
    p.add_argument("--base-revision", help="original base revision")
    p.add_argument("--revision", help="pinned model revision")
    p.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    p.add_argument("--device", default="auto")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--max-cases", type=int)
    p.add_argument("--sandbox", choices=["docker", "none"])
    p.add_argument("--allow-unsafe-execution", action="store_true")
    p.add_argument("--skip-benchmarks", action="store_true")
    p.add_argument("--benchmark-model", help="full model path for coding benchmarks")

    p = sub.add_parser("compare")
    p.add_argument("--base", required=True)
    p.add_argument("--trained", required=True)
    p.add_argument("--out")

    p = sub.add_parser("compare-reference")
    p.add_argument("--reference", required=True)
    p.add_argument("--report", required=True)
    p.add_argument("--out")

    p = sub.add_parser("reference")
    rsub = p.add_subparsers(dest="reference_command", required=True)
    rp = rsub.add_parser("validate")
    rp.add_argument("--reference", required=True)

    p = sub.add_parser("leakage")
    p.add_argument("--corpus", required=True)
    p.add_argument("--splits", required=True)
    p.add_argument("--fixtures", help="fixture directory or JSON file")
    p.add_argument("--out", help="write the full report here")

    p = sub.add_parser("doctor")
    p.add_argument("--target", default="auto", choices=["auto", "cpu", "gpu", "eval", "bench", "sandbox"])
    p.add_argument("--fixtures", default="fixtures")
    p.add_argument("--tools")
    p.add_argument("--config", default="configs/eval.yaml")
    p.add_argument("--json", action="store_true")
    p.add_argument("--no-manifest", action="store_true")

    p = sub.add_parser("fixtures")
    fsub = p.add_subparsers(dest="fixtures_command", required=True)
    fv = fsub.add_parser("verify")
    fv.add_argument("--fixtures", default="fixtures")
    fv.add_argument("--tools")
    fm = fsub.add_parser("manifest")
    fm.add_argument("--fixtures", default="fixtures")
    fm.add_argument("--out")
    fl = fsub.add_parser("lint")
    fl.add_argument("--fixtures", default="fixtures")
    fl.add_argument("--tools")

    p = sub.add_parser("benchmarks")
    bsub = p.add_subparsers(dest="benchmarks_command", required=True)
    bp = bsub.add_parser("pin")
    bp.add_argument("--config", default="configs/eval.yaml")
    bp.add_argument("--name")

    for name in ("train-cpt", "train-sft"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        p.add_argument("--data")
        p.add_argument("--out")
        p.add_argument("--eval-report")
        p.add_argument("--fixtures", default="fixtures")
        p.add_argument("--tools")

    p = sub.add_parser("verify-run")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--eval-report")
    p.add_argument("--base-report")
    p.add_argument("--checkpoint-manifest")
    p.add_argument("--fixtures", default="fixtures")
    p.add_argument("--tools")
    p.add_argument("--revision")
    p.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    p.add_argument("--device", default="auto")

    p = sub.add_parser("select")
    p.add_argument("--candidates", required=True, help="JSON list of candidate records")
    p.add_argument("--config", required=True)

    args = parser.parse_args(argv)
    try:
        return _dispatch(args)
    except MBFTError as exc:
        print(json.dumps({"error": str(exc), "type": type(exc).__name__}), file=sys.stderr)
        return exc.exit_code
    except Exception as exc:
        print(json.dumps({"error": str(exc), "type": type(exc).__name__}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
