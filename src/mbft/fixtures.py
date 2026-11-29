"""Fixture and tool-schema hashing, manifest creation, and verification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .errors import IntegrityError
from .hashing import canonical_json, file_record, sha256_file, sha256_json
from .tool_schema import validate_call

FIXTURE_NAMES = ("toolcall", "recovery", "notool", "instruct")


def _row_count(path: Path) -> int:
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def tools_metadata(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        return {
            "path": str(p),
            "exists": False,
            "sha256_raw": None,
            "sha256_canonical": None,
            "entries": 0,
        }
    raw = sha256_file(p)
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise IntegrityError(f"cannot parse tools schema {p}: {exc}") from exc
    entries = len(payload) if isinstance(payload, list) else 1
    return {
        "path": str(p),
        "exists": True,
        "sha256_raw": raw,
        "sha256_canonical": sha256_json(payload),
        "canonical": canonical_json(payload),
        "entries": entries,
    }


def fixture_files(root: str | Path) -> dict[str, dict[str, Any]]:
    base = Path(root)
    files: dict[str, dict[str, Any]] = {}
    for name in FIXTURE_NAMES:
        path = base / f"{name}.jsonl"
        if not path.is_file():
            continue
        files[f"{name}.jsonl"] = {
            "rows": _row_count(path),
            **file_record(path),
        }
    return files


def fixture_metadata(root: str | Path, tools_path: str | Path | None = None) -> dict[str, Any]:
    base = Path(root)
    files = fixture_files(base)
    tools = tools_metadata(tools_path or base / "tools.json")
    manifest_path = base / "MANIFEST.json"
    errors: list[str] = []
    manifest: dict[str, Any] | None = None
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"cannot parse manifest: {exc}")
        else:
            if not isinstance(manifest, dict):
                errors.append("manifest root must be an object")
                manifest = None
            manifest_dict = manifest if isinstance(manifest, dict) else None
            expected_files = (manifest_dict.get("files") if manifest_dict else None) or {}
            for name, record in expected_files.items():
                actual = files.get(name)
                if actual is None:
                    errors.append(f"missing fixture: {name}")
                    continue
                if actual.get("sha256") != record.get("sha256"):
                    errors.append(f"fixture hash mismatch: {name}")
                if actual.get("rows") != record.get("rows"):
                    errors.append(f"fixture row mismatch: {name}")
            for name in files:
                if name not in expected_files:
                    errors.append(f"unexpected fixture: {name}")
            if not tools.get("exists"):
                errors.append("tools file missing")
            expected_tools = (
                (manifest_dict.get("tools") or {}).get("sha256")
                if manifest_dict
                else None
            )
            if not isinstance(expected_tools, str) or len(expected_tools) != 64:
                errors.append("manifest tools hash is missing or invalid")
            elif expected_tools != tools.get("sha256_raw"):
                errors.append("tools hash mismatch")
    return {
        "root": str(base),
        "files": files,
        "tools": tools,
        "manifest": {
            "path": str(manifest_path),
            "exists": manifest_path.is_file(),
            "sha256": sha256_file(manifest_path) if manifest_path.is_file() else None,
            "payload": manifest,
        },
        "verified": bool(manifest_path.is_file()) and not errors,
        "errors": errors,
    }


def verify_fixtures(root: str | Path, tools_path: str | Path | None = None) -> dict[str, Any]:
    metadata = fixture_metadata(root, tools_path)
    if not metadata["manifest"]["exists"]:
        raise IntegrityError(f"fixture manifest not found: {Path(root) / 'MANIFEST.json'}")
    if metadata["errors"]:
        raise IntegrityError("; ".join(metadata["errors"]))
    return metadata


def write_manifest(root: str | Path, out: str | Path | None = None) -> dict[str, Any]:
    base = Path(root)
    files = fixture_files(base)
    tools = tools_metadata(base / "tools.json")
    payload = {
        "schema_version": 2,
        "files": {
            name: {"rows": record["rows"], "sha256": record["sha256"]}
            for name, record in files.items()
        },
        "tools": {
            "file": "tools.json",
            "sha256": tools.get("sha256_raw"),
            "sha256_canonical": tools.get("sha256_canonical"),
        },
    }
    target = Path(out) if out else base / "MANIFEST.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(target)
    return payload


def lint_fixtures(root: str | Path, tools_path: str | Path | None = None) -> dict[str, Any]:
    base = Path(root)
    p = Path(tools_path) if tools_path else base / "tools.json"
    errors: list[str] = []
    tools: Any = []
    if p.is_file():
        try:
            tools = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"tools parse failed: {exc}")
    if not isinstance(tools, list):
        errors.append("tools must be a list")
        tools = []
    known = {
        tool.get("function", {}).get("name")
        for tool in tools
        if isinstance(tool, dict) and isinstance(tool.get("function"), dict)
    }
    for name in FIXTURE_NAMES:
        path = base / f"{name}.jsonl"
        if not path.is_file():
            errors.append(f"missing fixture: {name}.jsonl")
            continue
        for index, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception as exc:
                errors.append(f"{name}.jsonl:{index}: invalid json: {exc}")
                continue
            if not isinstance(row, dict):
                errors.append(f"{name}.jsonl:{index}: row must be an object")
                continue
            selection = row.get("tools")
            if isinstance(selection, list):
                for entry in selection:
                    if isinstance(entry, str) and entry not in known:
                        errors.append(f"{name}.jsonl:{index}: unknown tool {entry}")
            if name == "toolcall":
                expect = row.get("expect") or {}
                tool = expect.get("tool")
                if tool:
                    ok, reason = validate_call(tool, expect.get("args") or {}, tools)
                    if not ok:
                        errors.append(f"{name}.jsonl:{index}: {reason}")
            if name == "recovery":
                fail = row.get("fail") or {}
                tool = fail.get("name")
                arguments = fail.get("arguments")
                if arguments is None:
                    arguments = fail.get("args") or {}
                if isinstance(tool, str):
                    ok, reason = validate_call(tool, arguments, tools)
                    if not ok:
                        errors.append(f"{name}.jsonl:{index}: {reason}")
    return {"ok": not errors, "errors": errors[:100], "error_count": len(errors)}
