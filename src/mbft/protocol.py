"""The pinned rendering, decoding, and parsing protocol.

Every arm is rendered, decoded, and parsed through this one definition. The
protocol hash changes if anything it pins changes, and the evaluator refuses
to compare two arms whose protocol hashes differ.

The tag strings match the tokenizer's native Qwen chat template so that
rendering, training, and evaluation all use the model's own serialization.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, cast

ASSISTANT_START = "<|im_start|>assistant"
TURN_END = "<|im_end|>"
TAG_OPEN = "<tool_call>"
TAG_CLOSE = "</tool_call>"
RESULT_MARKERS = ("<|tool_result|>", "<tool_response>", "</tool_response>")

STRICT_RE = re.compile(
    re.escape(TAG_OPEN) + r"\s*(\{.*?\})\s*" + re.escape(TAG_CLOSE), re.S
)
THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def canon(obj: dict) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False)


def _normalize(obj: Any) -> dict | None:
    if not isinstance(obj, dict):
        return None
    name = obj.get("name")
    args = obj.get("arguments")
    if not isinstance(name, str) or not name:
        return None
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            return None
    if not isinstance(args, dict):
        return None
    return {"name": name, "arguments": args}


def _first_result_index(text: str) -> int:
    positions = [text.find(m) for m in RESULT_MARKERS]
    positions = [p for p in positions if p >= 0]
    return min(positions) if positions else len(text)


def _tagged_calls(text: str) -> list[tuple[int, dict]]:
    found = []
    for match in STRICT_RE.finditer(text):
        try:
            obj = json.loads(match.group(1))
        except Exception:
            continue
        call = _normalize(obj)
        if call:
            found.append((match.start(), call))
    return found


def _bare_calls(text: str) -> list[tuple[int, dict]]:
    decoder = json.JSONDecoder()
    found = []
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[i:])
        except Exception:
            continue
        call = _normalize(obj)
        if call:
            found.append((i, call))
    return found


def parse_tool_calls(text: str, mode: str = "strict") -> list[dict]:
    """Parse tool calls from generated text.

    strict: only literal tagged blocks.
    tolerant: tagged blocks plus bare JSON objects, only before the first
    tool result marker.
    """
    text = THINK_RE.sub("", text or "")
    if mode == "strict":
        return [c for _, c in sorted(_tagged_calls(text), key=lambda x: x[0])]
    if mode != "tolerant":
        raise ValueError(f"unknown parser mode {mode!r}")
    head = text[: _first_result_index(text)]
    found = _tagged_calls(head) + _bare_calls(head)
    found.sort(key=lambda x: x[0])
    out: list[dict] = []
    seen: set[str] = set()
    for _, call in found:
        key = canon(call)
        if key in seen:
            continue
        seen.add(key)
        out.append(call)
    return out


def crop_ids(
    ids: list[int], max_len: int, head: int | None = None, tail: int | None = None
) -> tuple[list[int], int]:
    """Head/tail crop with an exact dropped-token count."""
    if len(ids) <= max_len:
        return list(ids), 0
    if head is None:
        head = max_len // 2
    if tail is None:
        tail = max_len - head
    return list(ids[:head]) + list(ids[-tail:]), len(ids) - max_len


def assistant_spans(text: str, start: str, end: str) -> list[tuple[int, int]]:
    """Character spans of each assistant block, excluding the role header."""
    spans: list[tuple[int, int]] = []
    pos = 0
    while True:
        i = text.find(start, pos)
        if i < 0:
            break
        content_start = i + len(start)
        if text[content_start : content_start + 1] == "\n":
            content_start += 1
        j = text.find(end, content_start)
        block_end = (j + len(end)) if j >= 0 else len(text)
        spans.append((content_start, block_end))
        pos = block_end
    return spans


@dataclass(frozen=True)
class Protocol:
    model_id: str = "Qwen/Qwen3-0.6B-Base"
    template: str = "native_chat"
    assistant_start: str = ASSISTANT_START
    turn_end: str = TURN_END
    max_len: int = 6144
    crop_head: int = 3072
    crop_tail: int = 3072
    parser_mode: str = "strict"
    do_sample: bool = False
    seed: int = 0
    max_new_tokens: dict = field(
        default_factory=lambda: {
            "toolcall": 200,
            "recovery": 300,
            "notool": 256,
            "instruct": 256,
        }
    )

    def to_dict(self) -> dict:
        return asdict(self)

    def hash(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, data: dict) -> Protocol:
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})

    @classmethod
    def from_yaml(cls, path: str | Path) -> Protocol:
        import yaml

        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        protocol = data.get("protocol", data)
        return cls.from_dict(protocol)


def _normalize_tool_call(call: Any) -> dict[str, Any]:
    if not isinstance(call, dict):
        return {"id": "", "type": "function", "function": {"name": "", "arguments": "{}"}}
    function = call.get("function") if isinstance(call.get("function"), dict) else None
    name = function.get("name") if function else call.get("name")
    arguments = function.get("arguments") if function else call.get("arguments")
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments or {}, ensure_ascii=False)
    return {
        "id": str(call.get("id") or ""),
        "type": "function",
        "function": {
            "name": str(name or ""),
            "arguments": arguments,
        },
    }


def _normalize_messages(messages: list[dict]) -> list[dict]:
    normalized: list[dict] = []
    for message in messages:
        row = dict(message)
        content = row.get("content")
        if not isinstance(content, str):
            row["content"] = "" if content is None else str(content)
        calls = row.get("tool_calls")
        if isinstance(calls, list):
            row["tool_calls"] = [_normalize_tool_call(call) for call in calls]
        normalized.append(row)
    return normalized


class ChatTokenizer:
    """Thin wrapper around a Hugging Face tokenizer's native chat template."""

    def __init__(
        self,
        model_id: str,
        trust_remote_code: bool = False,
        *,
        local_files_only: bool = False,
        tokenizer: Any | None = None,
    ) -> None:
        self.model_id = model_id
        if tokenizer is not None:
            self._tok = tokenizer
        else:
            from transformers import AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained(
                model_id,
                trust_remote_code=trust_remote_code,
                local_files_only=local_files_only,
            )

    @property
    def eos_id(self) -> int | None:
        return self._tok.eos_token_id

    @property
    def pad_id(self) -> int | None:
        return self._tok.pad_token_id or self._tok.eos_token_id

    def render_text(
        self, messages: list[dict], tools: list[dict] | None = None
    ) -> str:
        return cast(
            str,
            self._tok.apply_chat_template(
                _normalize_messages(messages),
                tools=cast(Any, tools) if tools else None,
                tokenize=False,
                add_generation_prompt=False,
            ),
        )

    def render_ids(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        add_generation_prompt: bool = True,
    ) -> list[int]:
        result = cast(
            Any,
            self._tok.apply_chat_template(
                _normalize_messages(messages),
                tools=cast(Any, tools) if tools else None,
                tokenize=True,
                add_generation_prompt=add_generation_prompt,
            ),
        )
        if hasattr(result, "get"):
            result = result.get("input_ids") or result.get("ids")
        if hasattr(result, "tolist"):
            result = result.tolist()
        if isinstance(result, (list, tuple)) and result and isinstance(result[0], (list, tuple)):
            result = result[0]
        if not isinstance(result, (list, tuple)):
            raise ValueError("apply_chat_template did not return token ids")
        return [int(value) for value in result]

    def tokenize_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        encoded = self._tok(
            text, add_special_tokens=False, return_offsets_mapping=True
        )
        return list(encoded["input_ids"]), [
            tuple(p) for p in encoded["offset_mapping"]
        ]
