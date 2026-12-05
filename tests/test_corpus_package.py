from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from zipfile import ZipFile

TOOL = Path(__file__).resolve().parents[1] / "tools" / "package_corpus.py"
SPEC = importlib.util.spec_from_file_location("package_corpus", TOOL)
assert SPEC is not None and SPEC.loader is not None
package_corpus = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(package_corpus)


def _make_source(tmp_path: Path) -> Path:
    source = tmp_path / "corpus-source"
    (source / "episodes").mkdir(parents=True)
    entries = []
    for index in range(72):
        episode_id = f"{index:016x}"
        directory = source / "episodes" / episode_id
        directory.mkdir()
        sample = directory / f"{episode_id}.sample.jsonl"
        sample.write_text(json.dumps({"id": episode_id}) + "\n", encoding="utf-8")
        (directory / f"{episode_id}.episode.jsonl").write_text("[]\n", encoding="utf-8")
        (directory / "finalization.json").write_text("{}", encoding="utf-8")
        evidence = directory / "evidence"
        evidence.mkdir()
        (evidence / "briefing_policy.json").write_text(
            json.dumps({"sft_eligible": True, "git_guidance": "ok"}),
            encoding="utf-8",
        )
        entries.append(
            {
                "task_id": episode_id,
                "tier": "cpt",
                "rule": "R5",
                "path": f"episodes/{episode_id}/{episode_id}.sample.jsonl",
                "sha256": hashlib.sha256(sample.read_bytes()).hexdigest(),
            }
        )
    catalog = {
        "kind": "megabit.dataset.catalog",
        "schema": 1,
        "count": 72,
        "episodes": entries,
    }
    (source / "catalog.json").write_text(json.dumps(catalog), encoding="utf-8")
    for name in ("README.md", "LICENSE", "verify.py"):
        (source / name).write_text(name, encoding="utf-8")
    return source


def test_package_corpus_builds_from_catalog_without_retired_manifest(tmp_path: Path) -> None:
    source = _make_source(tmp_path)
    out = tmp_path / "corpus.zip"
    hash_out = tmp_path / "CORPUS_ZIP_SHA256.txt"
    payload = package_corpus.build(source, out, hash_out)

    assert payload["sample_rows"] == 72
    assert payload["episode_rows"] == 72
    assert payload["contract_version"] == "v4"
    assert hash_out.is_file()
    with ZipFile(out) as archive:
        names = archive.namelist()
        samples = [name for name in names if name.endswith(".sample.jsonl")]
        episodes = [name for name in names if name.endswith(".episode.jsonl")]
        assert len(samples) == 72
        assert len(episodes) == 72
        assert sum(1 for name in names if name.endswith("briefing_policy.json")) == 72
        assert any("/evidence/" in name for name in names)
        assert all(name.startswith("corpus/episodes/") for name in samples)
        assert "corpus/training_manifest.json" not in names
        assert "corpus/catalog.json" in names
        assert "corpus/verify.py" in names


def test_package_corpus_rejects_digest_mismatch(tmp_path: Path) -> None:
    source = _make_source(tmp_path)
    # corrupt one catalog sha256
    catalog = json.loads((source / "catalog.json").read_text(encoding="utf-8"))
    catalog["episodes"][0]["sha256"] = "0" * 64
    (source / "catalog.json").write_text(json.dumps(catalog), encoding="utf-8")
    try:
        package_corpus.build(source, tmp_path / "c.zip", tmp_path / "h.txt")
    except SystemExit as exc:
        assert "hash mismatch" in str(exc)
    else:
        raise AssertionError("expected digest mismatch to fail")
