"""One evaluation entry point for a base model and a trained model.

The same protocol, fixtures, parser, decode settings, and graders are used for
every arm. A dry run exercises the entire path with a stub model and no GPU.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Protocol as TypingProtocol

from . import (
    eval_coding,
    eval_instruct,
    eval_notool,
    eval_recovery,
    eval_toolcall,
)
from .protocol import Protocol, TAG_CLOSE, TAG_OPEN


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
    """Offline stand-in used by --dry-run. It returns protocol-shaped text."""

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
    def __init__(self, model_id: str, protocol: Protocol) -> None:
        import torch
        from transformers import AutoModelForCausalLM

        from .protocol import ChatTokenizer

        self._torch = torch
        self._tokenizer = ChatTokenizer(model_id)
        self._model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16, device_map="auto"
        )
        self._model.eval()
        self._protocol = protocol

    def generate(
        self,
        messages: list[dict],
        tools: list[dict] | None,
        max_new_tokens: int,
        case: dict | None = None,
    ) -> str:
        ids = self._tokenizer.render_ids(
            messages, tools, add_generation_prompt=True
        )
        ids, dropped = self._protocol_crop(ids)
        tensor = self._torch.tensor([ids], device=self._model.device)
        with self._torch.no_grad():
            out = self._model.generate(
                tensor,
                max_new_tokens=max_new_tokens,
                do_sample=self._protocol.do_sample,
                pad_token_id=self._tokenizer.pad_id,
                eos_token_id=self._tokenizer.eos_id,
            )
        generated = out[0][len(ids) :]
        return self._tokenizer._tok.decode(
            generated, skip_special_tokens=True
        )

    def _protocol_crop(self, ids: list[int]) -> tuple[list[int], int]:
        from .protocol import crop_ids

        return crop_ids(
            ids, self._protocol.max_len,
            self._protocol.crop_head, self._protocol.crop_tail,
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
    for message in case.get("messages") or []:
        if message.get("role") == "system":
            return list(case["messages"])
    messages = [{"role": "system", "content": system}]
    messages.append({"role": "user", "content": case["prompt"]})
    return messages


def _summarize(results: list[dict]) -> dict[str, Any]:
    total = len(results)
    passed = sum(1 for r in results if r.get("passed"))
    return {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "failures": [r for r in results if not r.get("passed")][:50],
    }


def run(
    model: Model,
    protocol: Protocol,
    fixtures: dict[str, list[dict]],
    tools: list[dict],
    *,
    arm: str,
    system: str,
    coding_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    legs: dict[str, Any] = {}
    coding_hash = eval_coding.config_hash(coding_config or {})
    toolcall_results = []
    for case in fixtures.get("toolcall", []):
        messages = _messages_for(case, system)
        text = model.generate(
            messages, tools, protocol.max_new_tokens["toolcall"], case
        )
        toolcall_results.append(eval_toolcall.grade(case, text, tools))
    legs["toolcall"] = _summarize(toolcall_results)

    recovery_results = []
    for case in fixtures.get("recovery", []):
        case = dict(case, kind="recovery")
        messages = case.get("messages") or [
            {"role": "user", "content": case["prompt"]}
        ]
        text = model.generate(
            messages, tools, protocol.max_new_tokens["recovery"], case
        )
        recovery_results.append(eval_recovery.grade(case, text, tools))
    legs["recovery"] = _summarize(recovery_results)

    notool_results = []
    for case in fixtures.get("notool", []):
        case = dict(case, kind="notool")
        messages = _messages_for(case, system)
        text = model.generate(
            messages, tools, protocol.max_new_tokens["notool"], case
        )
        notool_results.append(eval_notool.grade(case, text, tools))
    legs["notool"] = _summarize(notool_results)

    instruct_results = []
    for case in fixtures.get("instruct", []):
        case = dict(case, kind="instruct")
        messages = _messages_for(case, system)
        text = model.generate(
            messages, tools, protocol.max_new_tokens["instruct"], case
        )
        instruct_results.append(eval_instruct.grade(case, text, tools))
    legs["instruct"] = _summarize(instruct_results)

    if coding_config:
        legs["coding"] = eval_coding.run_all(coding_config)
    else:
        legs["coding"] = {
            "total": 0,
            "passed": 0,
            "failed": 0,
            "adapters": [],
            "config_hash": coding_hash,
            "skipped": True,
            "reason": "no_coding_config",
        }

    return {
        "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "arm": arm,
        "protocol_hash": protocol.hash(),
        "benchmarks_hash": coding_hash,
        "protocol": protocol.to_dict(),
        "legs": legs,
    }


def write_report(path: str | Path, report: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return path


def evaluate_path(
    model_id: str,
    protocol: Protocol,
    fixtures_dir: str | Path,
    tools: list[dict],
    *,
    system: str = "",
) -> dict[str, Any]:
    """Evaluate a saved model path with the same harness used for every arm."""

    fixtures = load_fixtures(fixtures_dir)
    model = TransformersModel(model_id, protocol)
    return run(model, protocol, fixtures, tools, arm=model_id, system=system)


def compare(base: dict[str, Any], trained: dict[str, Any]) -> dict[str, Any]:
    if base["protocol_hash"] != trained["protocol_hash"]:
        raise ValueError("protocol hash mismatch: arms are not comparable")
    if base.get("benchmarks_hash") != trained.get("benchmarks_hash"):
        raise ValueError("benchmarks hash mismatch: arms are not comparable")
    deltas = {}
    for name in base["legs"]:
        b = base["legs"][name]
        t = trained["legs"].get(name, {})
        deltas[name] = {
            "base": b.get("passed"),
            "trained": t.get("passed"),
            "delta": (t.get("passed", 0) or 0) - (b.get("passed", 0) or 0),
        }
    return {
        "comparable": True,
        "protocol_hash": base["protocol_hash"],
        "deltas": deltas,
    }
