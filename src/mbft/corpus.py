"""Load episode rows from a corpus directory.

The loader is deliberately narrow: it reads only
``episodes/<id>/<id>.sample.jsonl`` and returns the fields the pipelines need.
It does not read raw logs, evidence files, or anything outside the corpus.

The published corpus has 72 trajectories, 2,787 raw tool calls on the
transcript, and 2,482 shipped tool calls. JSONL is read by splitting on `\\n`
only, never `str.splitlines`, so a U+2028/U+2029 inside a string is safe.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: labels that may enter a training output unconditionally
TRAINABLE_LABELS = frozenset({"action_only", "legacy_unplanned"})
#: labels that may enter a training output as documented optional action rows
OPTIONAL_LABELS = frozenset({"network_dependent", "quarantine_test_only"})
#: labels that may enter the supervised split
SFT_LABELS = frozenset({"action_only"})
#: labels that are excluded, with a recorded reason
EXCLUDED_LABELS = frozenset({"research_only"})

VALID_ROLES = frozenset({"system", "user", "assistant", "tool"})


class CorpusError(ValueError):
    """A corpus row is missing or malformed."""


@dataclass(frozen=True)
class Episode:
    id: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    metadata: dict[str, Any]
    verification: dict[str, Any]
    path: Path

    @property
    def label(self) -> str:
        return str(self.metadata.get("split") or "unknown")

    @property
    def tests_passed(self) -> bool:
        return self.verification.get("passed") is True

    @property
    def reasoning_available(self) -> bool:
        return self.metadata.get("reasoning_available") is True

    @property
    def briefing_ineligible(self) -> bool:
        return (
            self.metadata.get("sft_eligible") is False
            or self.metadata.get("git_guidance") == "false_git_useless"
        )


def iter_sample_paths(root: str | Path) -> Iterator[Path]:
    root = Path(root)
    episodes = root / "episodes"
    if not episodes.is_dir():
        raise CorpusError(f"no episodes directory under {root}")
    yield from sorted(episodes.glob("*/*.sample.jsonl"))


def _check_messages(episode_id: str, messages: Any) -> list[dict[str, Any]]:
    if not isinstance(messages, list) or not messages:
        raise CorpusError(f"{episode_id}: messages must be a non-empty list")
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise CorpusError(f"{episode_id}: message {index} is not an object")
        role = message.get("role")
        if role not in VALID_ROLES:
            raise CorpusError(f"{episode_id}: message {index} has role {role!r}")
        if "content" in message and message["content"] is not None:
            if not isinstance(message["content"], str):
                raise CorpusError(f"{episode_id}: message {index} content must be a string")
        if role == "assistant":
            calls = message.get("tool_calls") or []
            if not isinstance(calls, list):
                raise CorpusError(f"{episode_id}: message {index} tool_calls must be a list")
            for call in calls:
                normalize_call(episode_id, call)
    return messages


def _check_tools(episode_id: str, tools: Any) -> list[dict[str, Any]]:
    if tools is None:
        return []
    if not isinstance(tools, list):
        raise CorpusError(f"{episode_id}: tools must be a list")
    for index, tool in enumerate(tools):
        if not isinstance(tool, dict):
            raise CorpusError(f"{episode_id}: tool {index} must be an object")
        function = tool.get("function")
        if not isinstance(function, dict) or not isinstance(function.get("name"), str) or not function["name"]:
            raise CorpusError(f"{episode_id}: tool {index} without a function name")
    return tools


def _attach_briefing_policy(path: Path, metadata: dict[str, Any]) -> None:
    policy_path = path.parent / "evidence" / "briefing_policy.json"
    if not policy_path.is_file():
        return
    try:
        policy = json.loads(policy_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise CorpusError(f"{path}: invalid briefing policy: {exc}") from exc
    if not isinstance(policy, dict):
        raise CorpusError(f"{path}: briefing policy must be an object")
    metadata["briefing_policy"] = policy
    metadata["sft_eligible"] = policy.get("sft_eligible")
    metadata["git_guidance"] = policy.get("git_guidance")


def load_episode(path: str | Path) -> Episode:
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CorpusError(f"cannot read {path}: {exc}") from exc
    rows = [line for line in text.split("\n") if line.strip()]
    if len(rows) != 1:
        raise CorpusError(f"{path}: expected exactly one row, found {len(rows)}")
    try:
        row = json.loads(rows[0])
    except json.JSONDecodeError as exc:
        raise CorpusError(f"{path}: invalid JSON: {exc}") from exc
    if not isinstance(row, dict):
        raise CorpusError(f"{path}: episode row must be an object")

    episode_id = str(row.get("id") or path.name.split(".")[0])
    messages = _check_messages(episode_id, row.get("messages"))
    tools = _check_tools(episode_id, row.get("tools"))
    raw_metadata = row.get("metadata")
    raw_verification = row.get("verification")
    metadata: dict[str, Any] = raw_metadata if isinstance(raw_metadata, dict) else {}
    verification: dict[str, Any] = (
        raw_verification if isinstance(raw_verification, dict) else {}
    )
    _attach_briefing_policy(path, metadata)
    return Episode(
        id=episode_id,
        messages=messages,
        tools=tools,
        metadata=metadata,
        verification=verification,
        path=path,
    )


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL file. Split on `\\n` only so U+2028/U+2029 inside strings are safe."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise CorpusError(f"cannot read {path}: {exc}") from exc
    rows: list[dict[str, Any]] = []
    for line in text.split("\n"):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CorpusError(f"{path}: invalid JSON line: {exc}") from exc
        if not isinstance(value, dict):
            raise CorpusError(f"{path}: JSONL row must be an object")
        rows.append(value)
    return rows


def load_corpus(root: str | Path) -> list[Episode]:
    """Load every `episodes/<id>/<id>.sample.jsonl` (72 in the published corpus)."""
    episodes = [load_episode(path) for path in iter_sample_paths(root)]
    if not episodes:
        raise CorpusError(f"no episode rows under {root}")
    ids = [episode.id for episode in episodes]
    if len(ids) != len(set(ids)):
        raise CorpusError("duplicate episode ids in corpus")
    return episodes


def normalize_call(episode_id: str, call: Any) -> dict[str, Any]:
    """Return ``{name, arguments}`` from a flat or OpenAI-shaped call."""

    if not isinstance(call, dict):
        raise CorpusError(f"{episode_id}: tool call is not an object")
    function = call.get("function")
    source = function if isinstance(function, dict) else call
    name = source.get("name")
    arguments = source.get("arguments")
    name_ok = isinstance(name, str) and bool(name)
    # A kept rejection is a real model call that failed to parse. It stays in
    # the data with an empty arguments object and its verbatim raw text, so a
    # builder must not raise on it. A nameless rejection is kept too: it is
    # returned, not refused. Rejection is detected before the name check.
    if call.get("parse_status") == "error":
        return {
            "name": name if name_ok else "",
            "arguments": {},
            "parse_status": "error",
            "arguments_raw": str(call.get("arguments_raw") or ""),
        }
    if not name_ok:
        raise CorpusError(f"{episode_id}: tool call without a name")
    if arguments is None:
        arguments = {}
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError as exc:
            raise CorpusError(
                f"{episode_id}: tool call arguments are not JSON: {exc}"
            ) from exc
    if not isinstance(arguments, dict):
        raise CorpusError(f"{episode_id}: tool call arguments are not an object")
    return {"name": name, "arguments": arguments}


def tool_calls(message: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        normalize_call("<message>", call)
        for call in (message.get("tool_calls") or [])
    ]


def assistant_turns(
    messages: list[dict[str, Any]],
) -> Iterator[tuple[int, dict[str, Any]]]:
    for index, message in enumerate(messages):
        if message.get("role") == "assistant":
            yield index, message


def has_content(message: dict[str, Any]) -> bool:
    content = message.get("content")
    return isinstance(content, str) and bool(content.strip())


def is_tool_use(message: dict[str, Any]) -> bool:
    return bool(message.get("tool_calls"))


def is_no_tool(message: dict[str, Any]) -> bool:
    return has_content(message) and not message.get("tool_calls")


def summary(episodes: list[Episode]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for episode in episodes:
        counts[episode.label] = counts.get(episode.label, 0) + 1
    return dict(sorted(counts.items()))
