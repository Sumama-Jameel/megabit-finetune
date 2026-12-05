"""Deterministic release manifest + verify-release. Repo-only; no builder import.

A downloaded artifact is checked against a sidecar digest manifest. A tampered
wheel fails. No network, no GPU, no model download, no paid service.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _package_version() -> str:
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    for line in pyproject.splitlines():
        if line.strip().startswith("version"):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    return "0.0.0"


def manifest_for(artifact: Path) -> dict:
    artifact = artifact.resolve()
    return {
        "kind": "megabit.finetune.release",
        "schema_version": 1,
        "artifact": artifact.name,
        "sha256": _sha256(artifact),
        "bytes": artifact.stat().st_size,
        "package_version": _package_version(),
        # release names the corpus + fixture digests it was tested against, when known
        "corpus_release_digest": None,
        "fixture_manifest_sha256": (
            _sha256(ROOT / "fixtures" / "MANIFEST.json")
            if (ROOT / "fixtures" / "MANIFEST.json").is_file()
            else None
        ),
        "protocol": None,
    }


def write_manifest(artifact: Path, out: Path) -> Path:
    payload = manifest_for(artifact)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(out)
    return out


def verify_release(artifact: Path, manifest: Path) -> dict:
    """Re-check a downloaded artifact against its manifest without importing builder."""
    try:
        recorded = json.loads(manifest.read_text(encoding="utf-8"))
    except OSError as exc:
        return {"ok": False, "errors": [f"cannot read manifest: {exc}"]}
    except json.JSONDecodeError as exc:
        return {"ok": False, "errors": [f"invalid manifest json: {exc}"]}
    errors: list[str] = []
    if not artifact.is_file():
        return {"ok": False, "errors": [f"artifact not found: {artifact}"]}
    actual_sha = _sha256(artifact)
    actual_bytes = artifact.stat().st_size
    if recorded.get("sha256") != actual_sha:
        errors.append("sha256 mismatch; artifact tampered or wrong manifest")
    if recorded.get("bytes") != actual_bytes:
        errors.append("byte size mismatch")
    if recorded.get("artifact") not in (None, artifact.name):
        errors.append("artifact name mismatch")
    return {"ok": not errors, "errors": errors, "sha256": actual_sha}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="release")
    sub = parser.add_subparsers(dest="command", required=True)
    m = sub.add_parser("manifest")
    m.add_argument("artifact")
    m.add_argument("--out", required=True)
    v = sub.add_parser("verify-release")
    v.add_argument("artifact")
    v.add_argument("--manifest", required=True)
    args = parser.parse_args(argv)
    if args.command == "manifest":
        out = write_manifest(Path(args.artifact), Path(args.out))
        print(json.dumps({"ok": True, "manifest": str(out)}))
        return 0
    result = verify_release(Path(args.artifact), Path(args.manifest))
    print(json.dumps(result))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
