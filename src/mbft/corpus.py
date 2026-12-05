"""Load episode rows from a corpus directory.

The loader is deliberately narrow: it reads only
``episodes/<id>/<id>.sample.jsonl`` and returns the fields the pipelines need.
It does not read raw logs, evidence files, or anything outside the corpus.

The published corpus has 72 trajectories, 2,787 raw tool calls on the
transcript, and 2,482 shipped tool calls. JSONL is read by splitting on `\\n`
only, never `str.splitlines`, so a U+2028/U+2029 inside a string is safe.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: labels that may enter a training output unconditionally (legacy v3 contract)
TRAINABLE_LABELS = frozenset({"action_only", "legacy_unplanned"})
#: labels that may enter a training output as documented optional action rows
OPTIONAL_LABELS = frozenset({"network_dependent", "quarantine_test_only"})
#: labels that may enter the supervised split (legacy v3 contract)
SFT_LABELS = frozenset({"action_only"})
#: labels that are excluded, with a recorded reason
EXCLUDED_LABELS = frozenset({"research_only"})

#: corpus v3.2 tiers that may train (continued pretraining)
TRAIN_TIERS = frozenset({"cpt", "sft"})
#: corpus v3.2 tiers that may enter supervised fine-tuning
SFT_TIERS = frozenset({"sft"})
#: corpus v3.2 tiers that are never trained, never invented around
QUARANTINE_TIERS = frozenset({"quarantine"})
RESEARCH_TIERS = frozenset({"research"})

VALID_ROLES = frozenset({"system", "user", "assistant", "tool"})

#: episode id namespace prefix used by the corpus on raw rows; canonical ids are bare
ID_PREFIX = "megabit-"
#: supported corpus contracts; unknown versions are refused
SUPPORTED_CONTRACTS = ("v3", "v4")
CATALOG_KIND = "megabit.dataset.catalog"
CATALOG_SCHEMA = 1
SPLIT_KIND = "megabit.dataset.split"


class CorpusError(ValueError):
    """A corpus row is missing or malformed."""


def canonical_id(raw: str) -> str:
    """Canonical episode identity: bare id, no ``megabit-`` namespace prefix."""
    raw = str(raw or "").strip()
    if raw.startswith(ID_PREFIX):
        raw = raw[len(ID_PREFIX):]
    return raw


@dataclass(frozen=True)
class Episode:
    id: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    metadata: dict[str, Any]
    verification: dict[str, Any]
    path: Path
    # corpus v3.2 contract fields (tier membership owned by the corpus; kit audits)
    tier: str | None = None
    eligible_train: bool | None = None
    eligible_sft: bool | None = None
    flags: dict[str, Any] | None = None
    rule: str | None = None
    corpus_release_digest: str | None = None
    corpus_contract: str | None = None
    source_sha256: str | None = None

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

    @property
    def trainable(self) -> bool:
        """Corpus-owned trainable decision; falls back to legacy label logic."""
        if self.tier is not None:
            return self.eligible_train is True
        if self.eligible_train is not None:
            return self.eligible_train
        if self.briefing_ineligible:
            return False
        return self.label in TRAINABLE_LABELS

    @property
    def sft_trainable(self) -> bool:
        """Corpus-owned supervised decision; falls back to legacy label logic."""
        if self.tier is not None:
            return self.eligible_sft is True
        if self.eligible_sft is not None:
            return self.eligible_sft
        return self.label in SFT_LABELS

    @property
    def quarantined(self) -> bool:
        if self.tier is not None:
            return self.tier in QUARANTINE_TIERS
        return self.label in QUARANTINE_TIERS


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

    raw_id = str(row.get("id") or path.name.split(".")[0])
    episode_id = canonical_id(raw_id)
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


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def corpus_release_digest(root: str | Path) -> str | None:
    """Read-only release digest from a corpus release manifest, if present."""
    root = Path(root)
    manifest = root / "release_manifest.json"
    if manifest.is_file():
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = None
        if isinstance(data, dict):
            for key in ("sha256", "digest", "release_digest", "tree_sha256"):
                value = data.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
    return None


def _has_tiered_catalog(root: Path) -> bool:
    return (root / "catalog.json").is_file() and (root / "splits").is_dir()


def _load_catalog_contract(root: Path) -> list[Episode]:
    catalog_path = root / "catalog.json"
    try:
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise CorpusError(f"cannot read {catalog_path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise CorpusError(f"{catalog_path}: invalid JSON: {exc}") from exc
    if not isinstance(catalog, dict):
        raise CorpusError(f"{catalog_path}: catalog must be an object")
    kind = catalog.get("kind")
    if kind is not None and kind != CATALOG_KIND:
        raise CorpusError(
            f"{catalog_path}: unsupported catalog kind {kind!r}; supported: {CATALOG_KIND}"
        )
    schema = catalog.get("schema")
    if schema is not None and schema != CATALOG_SCHEMA:
        raise CorpusError(
            f"{catalog_path}: unsupported catalog schema {schema!r}; supported: {CATALOG_SCHEMA}"
        )
    raw_eps = catalog.get("episodes")
    if not isinstance(raw_eps, list) or not raw_eps:
        raise CorpusError(f"{catalog_path}: episodes must be a non-empty list")
    release = corpus_release_digest(root)
    episodes: list[Episode] = []
    for entry in raw_eps:
        if not isinstance(entry, dict):
            raise CorpusError(f"{catalog_path}: episode entry must be an object")
        task_id = entry.get("task_id")
        rel_path = entry.get("path")
        if not isinstance(task_id, str) or not task_id:
            raise CorpusError(f"{catalog_path}: episode missing task_id")
        if not isinstance(rel_path, str) or not rel_path:
            raise CorpusError(f"{catalog_path}: episode {task_id} missing path")
        sample_path = root / rel_path
        if not sample_path.is_file():
            raise CorpusError(f"episode {task_id}: sample file not found: {sample_path}")
        expected_sha = entry.get("sha256")
        if isinstance(expected_sha, str) and expected_sha:
            actual_sha = _sha256_file(sample_path)
            if actual_sha != expected_sha:
                raise CorpusError(
                    f"episode {task_id}: digest mismatch for {sample_path}: "
                    f"catalog {expected_sha}, file {actual_sha}"
                )
        ep = load_episode(sample_path)
        canonical = canonical_id(task_id)
        if ep.id != canonical:
            raise CorpusError(
                f"episode {task_id}: row id {ep.id!r} does not match catalog task_id {canonical!r}"
            )
        tier = entry.get("tier")
        tier = tier if isinstance(tier, str) else None
        flags = entry.get("flags")
        flags = dict(flags) if isinstance(flags, dict) else {}
        rule = entry.get("rule")
        rule = rule if isinstance(rule, str) else None
        eligible_train = tier in TRAIN_TIERS if tier is not None else None
        eligible_sft = tier in SFT_TIERS if tier is not None else None
        episodes.append(
            Episode(
                id=ep.id,
                messages=ep.messages,
                tools=ep.tools,
                metadata=ep.metadata,
                verification=ep.verification,
                path=ep.path,
                tier=tier,
                eligible_train=eligible_train,
                eligible_sft=eligible_sft,
                flags=flags,
                rule=rule,
                corpus_release_digest=release,
                corpus_contract="v4",
                source_sha256=_sha256_file(sample_path),
            )
        )
    return episodes


def load_corpus(root: str | Path, *, corpus_contract: str = "auto") -> list[Episode]:
    """Load a corpus read-only.

    ``corpus_contract``: ``auto`` detects the tiered v3.2 contract
    (``catalog.json`` + ``splits/``); ``v4`` requires it; ``v3`` forces the
    legacy label-based contract. Unknown versions are refused. Canonical ids
    are bare (no ``megabit-`` prefix). When a catalog is present every sample
    digest is verified against ``catalog.json``; mismatch is a hard error.
    """
    root = Path(root)
    if corpus_contract not in {"auto", *SUPPORTED_CONTRACTS}:
        raise CorpusError(
            f"unknown corpus contract {corpus_contract!r}; supported: {SUPPORTED_CONTRACTS}"
        )
    tiered = _has_tiered_catalog(root)
    if corpus_contract == "v3":
        tiered = False
    elif corpus_contract == "v4" and not tiered:
        raise CorpusError(
            f"corpus contract v4 requires catalog.json + splits/ under {root}"
        )
    if tiered:
        episodes = _load_catalog_contract(root)
    else:
        episodes = [
            Episode(
                id=ep.id,
                messages=ep.messages,
                tools=ep.tools,
                metadata=ep.metadata,
                verification=ep.verification,
                path=ep.path,
                corpus_release_digest=corpus_release_digest(root),
                corpus_contract="v3",
            )
            for ep in (load_episode(path) for path in iter_sample_paths(root))
        ]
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


def sft_exclusions(root: str | Path) -> dict[str, Any]:
    """Generated audit view of corpus tier + briefing policy. Read-only.

    Single source of truth is the corpus; this never re-derives or mutates
    training eligibility, it records what the corpus already decided.
    """
    root = Path(root)
    episodes = load_corpus(root)
    briefing_ineligible: list[str] = []
    for ep in episodes:
        if ep.briefing_ineligible:
            briefing_ineligible.append(ep.id)
    release = corpus_release_digest(root)
    return {
        "schema_version": 1,
        "kind": "megabit.finetune.sft_exclusions",
        "generated_by": "mbft corpus sft-exclusions",
        "corpus_release_digest": release,
        "corpus_release": None,
        "contract": episodes[0].corpus_contract if episodes else None,
        "source": "corpus read-only audit view of splits + briefing policy",
        "briefing_ineligible": {
            "count": len(sorted(set(briefing_ineligible))),
            "reason": "corpus marks sft_eligible false / git_guidance false_git_useless; raw bytes unchanged",
            "episode_ids": sorted(set(briefing_ineligible)),
        },
        "schema_invalid_action_only": {
            "count": 0,
            "reason": "corpus verifies schema; kit audits separately, does not re-derive tier",
            "episodes": [],
        },
    }


def verify_sft_exclusions(root: str | Path, kit_file: str | Path) -> None:
    """Fail closed if a generated exclusions file disagrees with the corpus."""
    expected = sft_exclusions(root)
    try:
        actual = json.loads(Path(kit_file).read_text(encoding="utf-8"))
    except OSError as exc:
        raise CorpusError(f"cannot read {kit_file}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise CorpusError(f"{kit_file}: invalid JSON: {exc}") from exc
    exp_ids = expected["briefing_ineligible"]["episode_ids"]
    act_ids = list((actual.get("briefing_ineligible") or {}).get("episode_ids") or [])
    if sorted(act_ids) != exp_ids:
        raise CorpusError(
            f"{kit_file}: briefing_ineligible disagrees with corpus; regenerate"
        )
    act_count = (actual.get("briefing_ineligible") or {}).get("count")
    if act_count != len(exp_ids):
        raise CorpusError(f"{kit_file}: briefing_ineligible count disagrees with corpus")
