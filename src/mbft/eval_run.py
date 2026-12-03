"""One evaluation entry point for real base, adapter, and merged models."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any
from typing import Protocol as TypingProtocol

from . import eval_coding, eval_instruct, eval_notool, eval_recovery, eval_toolcall
from .errors import ComparisonError, IntegrityError
from .fixtures import fixture_metadata, tools_metadata
from .hashing import sha256_file, sha256_json, sha256_text, sha256_tree, tree_digest
from .protocol import TAG_CLOSE, TAG_OPEN, Protocol
from .report import COMPARABILITY_KEYS, LEGS, validate_report

BENCHMARK_LEGS = ("evalplus", "livecodebench")
DEFAULT_SYSTEM = (
    "You are a careful coding assistant. Use the available tools "
    "to inspect the workspace before answering."
)
#: The no-tool leg measures a direct answer with no tools offered. It must not
#: reuse DEFAULT_SYSTEM, which tells the model to use tools, and it must pass
#: an empty tool list: the old leg offered every tool and then failed the model
#: for calling one (B01).
NO_TOOL_SYSTEM = "Answer directly. Do not call any tool."


class Model(TypingProtocol):
    def generate(
        self,
        messages: list[dict],
        tools: list[dict] | None,
        max_new_tokens: int,
        case: dict | None = None,
    ) -> str: ...


def _stub_answer(expect: dict) -> str:
    if "bullet_count" in expect:
        return "\n".join("- item" for _ in range(int(expect["bullet_count"])))
    include = list(expect.get("include") or [])
    text = " ".join(include) if include else "ok"
    if expect.get("uppercase"):
        text = text.upper()
    if expect.get("lowercase"):
        text = text.lower()
    if expect.get("starts_with"):
        text = f"{expect['starts_with']} {text}".strip()
    if expect.get("ends_with"):
        text = f"{text} {expect['ends_with']}".strip()
    minimum = int(expect.get("min_words") or 0)
    if minimum and len(text.split()) < minimum:
        text = text + " " + " ".join("word" for _ in range(minimum - len(text.split())))
    return text


class StubModel:
    """Offline smoke model. Its reports are never scores."""

    def generate(
        self,
        messages: list[dict],
        tools: list[dict] | None,
        max_new_tokens: int,
        case: dict | None = None,
    ) -> str:
        case = case or {}
        expect = case.get("expect") or {}
        if expect.get("no_call") or case.get("kind") in ("notool", "instruct"):
            return _stub_answer(expect)
        if case.get("kind") == "recovery":
            fail = case.get("fail") or {}
            name = fail.get("name") or "read"
            args_by_name = {
                "read": {"file_path": "/workspace/fixed.py"},
                "write": {"file_path": "/workspace/fixed.py", "content": "fixed\n"},
                "edit": {
                    "file_path": "/workspace/fixed.py",
                    "old_string": "old",
                    "new_string": "new",
                },
                "bash": {"command": "echo fixed"},
                "grep": {"pattern": "fixed", "path": "/workspace/fixed.py"},
                "glob": {"pattern": "**/*.py"},
                "todo_write": {"todos": []},
                "todo_read": {},
                "todoread": {},
            }
            return (
                TAG_OPEN + "\n"
                + json.dumps({"name": name, "arguments": args_by_name.get(name, {})})
                + "\n" + TAG_CLOSE
            )
        name = expect.get("tool") or "read"
        args = expect.get("args") or {"file_path": "/workspace/README.md"}
        return TAG_OPEN + "\n" + json.dumps({"name": name, "arguments": args}) + "\n" + TAG_CLOSE


class TransformersModel:
    def __init__(
        self,
        model_id: str,
        protocol: Protocol,
        *,
        revision: str | None = None,
        adapter_path: str | None = None,
        dtype: str = "auto",
        device: str = "auto",
        trust_remote_code: bool = False,
        local_files_only: bool = False,
        base_model_id: str | None = None,
        base_revision: str | None = None,
    ) -> None:
        from .model_loader import ModelSpec, load_model
        from .protocol import ChatTokenizer

        self._loaded = load_model(
            ModelSpec(
                model_id=model_id,
                revision=revision,
                adapter_path=adapter_path,
                dtype=dtype,
                device=device,
                trust_remote_code=trust_remote_code,
                local_files_only=local_files_only,
                lineage_base_id=base_model_id,
                lineage_base_revision=base_revision,
            )
        )
        self.model_id = model_id
        self._model = self._loaded.model
        self._tokenizer = ChatTokenizer(
            model_id,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
            tokenizer=self._loaded.tokenizer,
        )
        self._protocol = protocol
        self.metadata = self._loaded.metadata

    def generate(
        self,
        messages: list[dict],
        tools: list[dict] | None,
        max_new_tokens: int,
        case: dict | None = None,
    ) -> str:
        import torch

        ids = self._tokenizer.render_ids(messages, tools, add_generation_prompt=True)
        ids, _ = self._protocol_crop(ids)
        tensor = torch.tensor([ids], device=self._model.device)
        with torch.no_grad():
            out = self._model.generate(
                tensor,
                max_new_tokens=max_new_tokens,
                do_sample=self._protocol.do_sample,
                pad_token_id=self._tokenizer.pad_id,
                eos_token_id=self._tokenizer.eos_id,
            )
        generated = out[0][len(ids) :]
        decoded = self._tokenizer._tok.decode(generated, skip_special_tokens=True)
        if not isinstance(decoded, str):
            raise IntegrityError("tokenizer returned a non-string decode result")
        return decoded

    def _protocol_crop(self, ids: list[int]) -> tuple[list[int], int]:
        from .protocol import crop_ids

        return crop_ids(
            ids,
            self._protocol.max_len,
            self._protocol.crop_head,
            self._protocol.crop_tail,
        )


def load_fixtures(fixtures_dir: str | Path) -> dict[str, list[dict]]:
    root = Path(fixtures_dir)
    out: dict[str, list[dict]] = {}
    for name in ("toolcall", "recovery", "notool", "instruct"):
        path = root / f"{name}.jsonl"
        if not path.is_file():
            continue
        out[name] = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    return out


def _messages_for(case: dict, system: str) -> list[dict]:
    messages = case.get("messages") or []
    if isinstance(messages, list) and any(
        isinstance(message, dict) and message.get("role") == "system"
        for message in messages
    ):
        return list(messages)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": case["prompt"]},
    ]


def _selected_tools(case: dict, tools: list[dict]) -> list[dict]:
    selection = case.get("tools")
    if selection in (None, "all"):
        return tools
    if not isinstance(selection, list):
        return tools
    names = {item for item in selection if isinstance(item, str)}
    result = [item for item in selection if isinstance(item, dict)]
    for tool in tools:
        function = tool.get("function") if isinstance(tool, dict) else None
        name = function.get("name") if isinstance(function, dict) else None
        if name in names:
            result.append(tool)
    return result


def _prepared_case(case: dict, protocol: Protocol, **extra: Any) -> dict:
    return dict(case, parser_mode=protocol.parser_mode, **extra)


def _summarize(results: list[dict]) -> dict[str, Any]:
    total = len(results)
    passed = sum(1 for r in results if r.get("passed"))
    summary: dict[str, Any] = {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "failures": [r for r in results if not r.get("passed")][:50],
    }
    if total:
        summary["status"] = "ran"
    else:
        summary["status"] = "not_run"
        summary.setdefault("reason", "no_cases")
    return summary


def _limit(cases: list[dict], max_cases: int | None) -> list[dict]:
    return cases[:max_cases] if max_cases else cases


def _path_evidence(path: str | None) -> str | None:
    if not path:
        return None
    candidate = Path(path)
    if candidate.is_dir():
        return tree_digest(sha256_tree(candidate))
    if candidate.is_file():
        return sha256_file(candidate)
    return sha256_text(path)


def run_legs(
    model: Model,
    protocol: Protocol,
    fixtures: dict[str, list[dict]],
    tools: list[dict],
    *,
    system: str,
    max_cases: int | None = None,
) -> dict[str, Any]:
    legs: dict[str, Any] = {}

    toolcall_results = []
    for raw_case in _limit(fixtures.get("toolcall", []), max_cases):
        case = _prepared_case(raw_case, protocol)
        case_tools = _selected_tools(case, tools)
        messages = _messages_for(case, system)
        text = model.generate(messages, case_tools, protocol.max_new_tokens["toolcall"], case)
        toolcall_results.append(eval_toolcall.grade(case, text, case_tools))
    legs["toolcall"] = _summarize(toolcall_results)

    recovery_results = []
    for raw_case in _limit(fixtures.get("recovery", []), max_cases):
        case = _prepared_case(raw_case, protocol, kind="recovery")
        case_tools = _selected_tools(case, tools)
        messages = case.get("messages") or [{"role": "user", "content": case["prompt"]}]
        text = model.generate(messages, case_tools, protocol.max_new_tokens["recovery"], case)
        recovery_results.append(eval_recovery.grade(case, text, case_tools))
    legs["recovery"] = _summarize(recovery_results)

    notool_results = []
    for raw_case in _limit(fixtures.get("notool", []), max_cases):
        case = _prepared_case(raw_case, protocol, kind="notool")
        # No tools are offered at all, and the system prompt asks for a direct
        # answer. Measuring "does it avoid a tool" while handing it every tool
        # was the inversion this leg exists to fix.
        empty_tools: list[dict] = []
        messages = _messages_for(case, NO_TOOL_SYSTEM)
        text = model.generate(
            messages, empty_tools, protocol.max_new_tokens["notool"], case
        )
        result = eval_notool.grade(case, text, empty_tools)
        if "no_call" not in result:
            raise IntegrityError("no-tool grade must report no_call")
        notool_results.append(result)
    legs["notool"] = _summarize(notool_results)

    instruct_results = []
    for raw_case in _limit(fixtures.get("instruct", []), max_cases):
        case = _prepared_case(raw_case, protocol, kind="instruct")
        case_tools = _selected_tools(case, tools)
        messages = _messages_for(case, system)
        text = model.generate(messages, case_tools, protocol.max_new_tokens["instruct"], case)
        instruct_results.append(eval_instruct.grade(case, text, case_tools))
    legs["instruct"] = _summarize(instruct_results)

    return legs


def _coding_leg(
    *,
    mode: str,
    coding_config: dict[str, Any] | None,
    benchmark_model_path: str | None,
    out_dir: str | Path | None,
    sandbox: str,
    allow_unsafe: bool,
    benchmark_runner: Any | None,
) -> dict[str, Any]:
    if mode == "smoke":
        return {
            "total": 0,
            "passed": 0,
            "failed": 0,
            "status": "not_run",
            "available": False,
            "skipped": True,
            "reason": "smoke_mode",
            "benchmarks": {},
            "enabled": [],
            "config_hash": "",
        }
    benchmarks = (coding_config or {}).get("benchmarks") or {}
    enabled = [name for name, settings in benchmarks.items() if settings.get("enabled")]
    if not enabled:
        return {
            "total": 0,
            "passed": 0,
            "failed": 0,
            "status": "not_run",
            "available": False,
            "skipped": True,
            "reason": "no_enabled_benchmarks",
            "benchmarks": {},
            "enabled": [],
            "config_hash": eval_coding.config_hash({"benchmarks": benchmarks}),
        }
    if not benchmark_model_path:
        raise IntegrityError("benchmark model path is required when benchmarks are enabled")
    if not out_dir:
        raise IntegrityError("benchmark output directory is required")
    if benchmark_runner is not None:
        result = benchmark_runner(
            coding_config,
            model_path=benchmark_model_path,
            out_dir=out_dir,
            sandbox=sandbox,
            allow_unsafe=allow_unsafe,
        )
    else:
        result = eval_coding.run_benchmarks(
            coding_config or {},
            model_path=benchmark_model_path,
            out_dir=out_dir,
            sandbox=sandbox,
            allow_unsafe=allow_unsafe,
        )
    status = "ran" if result.get("total") else "not_run"
    payload = {**result, "status": status, "available": True, "skipped": False}
    if status == "ran":
        payload["reason"] = None
    else:
        payload.setdefault("reason", "benchmark run produced no cases")
    return payload


def run(
    model: Model,
    protocol: Protocol,
    fixtures: dict[str, list[dict]],
    tools: list[dict],
    *,
    arm: str,
    system: str,
    mode: str = "real",
    model_meta: dict[str, Any] | None = None,
    fixtures_meta: dict[str, Any] | None = None,
    tools_meta: dict[str, Any] | None = None,
    coding_config: dict[str, Any] | None = None,
    benchmark_model_path: str | None = None,
    out_dir: str | Path | None = None,
    sandbox: str = "docker",
    allow_unsafe: bool = False,
    max_cases: int | None = None,
    benchmark_runner: Any | None = None,
) -> dict[str, Any]:
    if mode not in ("real", "smoke"):
        raise IntegrityError("mode must be real or smoke")
    if model_meta is None:
        model_meta = {
            "kind": "smoke" if isinstance(model, StubModel) else "base",
            "id": getattr(model, "model_id", "unknown"),
            "revision": None,
            "adapter": None,
        }
    if fixtures_meta is None:
        fixtures_meta = {
            "root": None,
            "files": {},
            "tools": {},
            "manifest": {"path": None, "exists": False, "sha256": None, "payload": None},
            "verified": False,
            "errors": ["fixtures metadata not provided"],
        }
    if tools_meta is None:
        tools_meta = {"path": None, "exists": False, "sha256_raw": None, "sha256_canonical": None}
    legs = run_legs(
        model,
        protocol,
        fixtures,
        tools,
        system=system,
        max_cases=max_cases,
    )
    coding = _coding_leg(
        mode=mode,
        coding_config=coding_config,
        benchmark_model_path=benchmark_model_path,
        out_dir=out_dir,
        sandbox=sandbox,
        allow_unsafe=allow_unsafe,
        benchmark_runner=benchmark_runner,
    )
    legs["coding"] = coding
    benchmarks = {
        "config_hash": coding.get("config_hash") or eval_coding.config_hash({"benchmarks": {}}),
        "enabled": coding.get("enabled", []),
        "results": coding.get("benchmarks", {}),
    }
    comparability = {
        "system_hash": sha256_text(system),
        "max_cases": max_cases,
        "sandbox": sandbox,
        "allow_unsafe": allow_unsafe,
        "benchmark_model_hash": _path_evidence(benchmark_model_path),
    }
    report = {
        "schema_version": 3,
        "run_id": f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{arm}",
        "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": mode,
        "arm": arm,
        "model": model_meta,
        "protocol_hash": protocol.hash(),
        "protocol": protocol.to_dict(),
        "comparability": comparability,
        "fixtures": fixtures_meta,
        "tools": tools_meta,
        "benchmarks": benchmarks,
        "benchmarks_hash": benchmarks["config_hash"],
        "environment": {},
        "legs": legs,
        "logs": {},
    }
    if mode == "real":
        validate_report(report)
    return report


def evaluate_path(
    model_id: str,
    protocol: Protocol,
    fixtures_dir: str | Path,
    tools: list[dict],
    *,
    tools_path: str | Path | None = None,
    system: str = DEFAULT_SYSTEM,
    revision: str | None = None,
    adapter_path: str | None = None,
    dtype: str = "auto",
    device: str = "auto",
    trust_remote_code: bool = False,
    local_files_only: bool = False,
    base_model_id: str | None = None,
    base_revision: str | None = None,
    coding_config: dict[str, Any] | None = None,
    out_dir: str | Path | None = None,
    sandbox: str = "docker",
    allow_unsafe: bool = False,
) -> dict[str, Any]:
    """Evaluate a real saved model or adapter with the same harness."""

    fixture_root = Path(fixtures_dir)
    tools_file = Path(tools_path) if tools_path else fixture_root / "tools.json"
    meta = fixture_metadata(fixture_root, tools_file)
    fixtures = load_fixtures(fixture_root)
    model = TransformersModel(
        model_id,
        protocol,
        revision=revision,
        adapter_path=adapter_path,
        dtype=dtype,
        device=device,
        trust_remote_code=trust_remote_code,
        local_files_only=local_files_only,
        base_model_id=base_model_id,
        base_revision=base_revision,
    )
    return run(
        model,
        protocol,
        fixtures,
        tools,
        arm=adapter_path or model_id,
        system=system,
        mode="real",
        model_meta=model.metadata,
        fixtures_meta=meta,
        tools_meta=tools_metadata(tools_file),
        coding_config=coding_config,
        benchmark_model_path=model_id,
        out_dir=out_dir,
        sandbox=sandbox,
        allow_unsafe=allow_unsafe,
    )


def _gate(name: str, ok: bool, detail: Any) -> dict[str, Any]:
    return {"name": name, "ok": ok, "detail": detail}


def _leg_ready(leg: dict[str, Any]) -> bool:
    return not leg.get("skipped") and leg.get("available", True) is not False


def compare(base: dict[str, Any], trained: dict[str, Any]) -> dict[str, Any]:
    validate_report(base)
    validate_report(trained)
    gates: list[dict[str, Any]] = []
    for label, report in (("base", base), ("trained", trained)):
        gates.append(_gate(f"{label}.mode", report.get("mode") == "real", report.get("mode")))
    gates.append(
        _gate(
            "protocol",
            base.get("protocol_hash") == trained.get("protocol_hash"),
            {"base": base.get("protocol_hash"), "trained": trained.get("protocol_hash")},
        )
    )
    base_fixtures = base.get("fixtures") or {}
    trained_fixtures = trained.get("fixtures") or {}
    gates.append(
        _gate(
            "fixture_manifest",
            (base_fixtures.get("manifest") or {}).get("sha256")
            == (trained_fixtures.get("manifest") or {}).get("sha256"),
            {
                "base": (base_fixtures.get("manifest") or {}).get("sha256"),
                "trained": (trained_fixtures.get("manifest") or {}).get("sha256"),
            },
        )
    )
    gates.append(
        _gate(
            "fixture_files",
            sha256_json(base_fixtures.get("files") or {})
            == sha256_json(trained_fixtures.get("files") or {}),
            {"base": sha256_json(base_fixtures.get("files") or {}), "trained": sha256_json(trained_fixtures.get("files") or {})},
        )
    )
    gates.append(
        _gate(
            "tools_schema",
            (base.get("tools") or {}).get("sha256_canonical")
            == (trained.get("tools") or {}).get("sha256_canonical"),
            {
                "base": (base.get("tools") or {}).get("sha256_canonical"),
                "trained": (trained.get("tools") or {}).get("sha256_canonical"),
            },
        )
    )
    base_bench = base.get("benchmarks") or {}
    trained_bench = trained.get("benchmarks") or {}
    gates.append(
        _gate(
            "benchmark_config",
            base_bench.get("config_hash") == trained_bench.get("config_hash"),
            {"base": base_bench.get("config_hash"), "trained": trained_bench.get("config_hash")},
        )
    )
    gates.append(
        _gate(
            "benchmark_set",
            sorted(base_bench.get("enabled") or []) == sorted(trained_bench.get("enabled") or []),
            {"base": base_bench.get("enabled"), "trained": trained_bench.get("enabled")},
        )
    )
    base_model = base.get("model") or {}
    trained_model = trained.get("model") or {}
    base_lineage = base_model.get("lineage") or {}
    trained_lineage = trained_model.get("lineage") or {}
    gates.append(
        _gate(
            "base_model",
            base_lineage.get("base_id") == trained_lineage.get("base_id")
            and base_lineage.get("base_revision") == trained_lineage.get("base_revision"),
            {"base": base_lineage, "trained": trained_lineage},
        )
    )
    base_cmp = base.get("comparability") or {}
    trained_cmp = trained.get("comparability") or {}
    for key in COMPARABILITY_KEYS:
        gates.append(
            _gate(
                f"comparability.{key}",
                base_cmp.get(key) == trained_cmp.get(key),
                {"base": base_cmp.get(key), "trained": trained_cmp.get(key)},
            )
        )
    for name in BENCHMARK_LEGS:
        b = (base_bench.get("results") or {}).get(name)
        t = (trained_bench.get("results") or {}).get(name)
        if b is None and t is None:
            continue
        if b is None or t is None:
            gates.append(
                _gate(
                    f"benchmark.{name}",
                    False,
                    {"base": (b or {}).get("fingerprint"), "trained": (t or {}).get("fingerprint")},
                )
            )
            continue
        gates.append(
            _gate(
                f"benchmark.{name}",
                b.get("available") is True
                and t.get("available") is True
                and b.get("fingerprint") == t.get("fingerprint"),
                {
                    "base": (b or {}).get("fingerprint"),
                    "trained": (t or {}).get("fingerprint"),
                },
            )
        )
    benchmarks_enabled = sorted(base_bench.get("enabled") or [])
    for name in LEGS:
        b = (base.get("legs") or {}).get(name) or {}
        t = (trained.get("legs") or {}).get(name) or {}
        if name == "coding" and not benchmarks_enabled:
            ok = b.get("skipped") is True and t.get("skipped") is True
        else:
            ok = _leg_ready(b) and _leg_ready(t)
        gates.append(
            _gate(
                f"leg.{name}",
                ok,
                {"base": b.get("reason"), "trained": t.get("reason")},
            )
        )
    failures = [gate for gate in gates if not gate["ok"]]
    if failures:
        details = "; ".join(f"{gate['name']}: {gate['detail']}" for gate in failures)
        raise ComparisonError(f"reports are not comparable: {details}")
    deltas: dict[str, Any] = {}
    for name in LEGS:
        b = (base.get("legs") or {}).get(name) or {}
        t = (trained.get("legs") or {}).get(name) or {}
        deltas[name] = {
            "base": b.get("passed"),
            "trained": t.get("passed"),
            "delta": int(t.get("passed", 0)) - int(b.get("passed", 0)),
        }
    metric_deltas: dict[str, Any] = {}
    for name in BENCHMARK_LEGS:
        b = (base_bench.get("results") or {}).get(name) or {}
        t = (trained_bench.get("results") or {}).get(name) or {}
        if not b and not t:
            continue
        metric_deltas[name] = {}
        for metric in sorted(set(b.get("metrics") or {}) | set(t.get("metrics") or {})):
            bv = (b.get("metrics") or {}).get(metric)
            tv = (t.get("metrics") or {}).get(metric)
            if isinstance(bv, (int, float)) and isinstance(tv, (int, float)):
                metric_deltas[name][metric] = {
                    "base": bv,
                    "trained": tv,
                    "delta": tv - bv,
                }
    return {
        "comparable": True,
        "protocol_hash": base["protocol_hash"],
        "gates": gates,
        "deltas": deltas,
        "metric_deltas": metric_deltas,
    }
