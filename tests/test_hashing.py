from __future__ import annotations

from mbft.hashing import (
    canonical_json,
    file_record,
    sha256_bytes,
    sha256_file,
    sha256_json,
    sha256_text,
    sha256_tree,
    tree_digest,
)


def test_hash_primitives() -> None:
    assert sha256_bytes(b"abc") == sha256_text("abc")
    assert sha256_json({"b": 1, "a": 2}) == sha256_json({"a": 2, "b": 1})
    assert canonical_json({"b": 1, "a": 2}) == '{"a":2,"b":1}'


def test_file_and_tree_records(tmp_path) -> None:
    first = tmp_path / "a.txt"
    second = tmp_path / "b.txt"
    first.write_text("one", encoding="utf-8")
    second.write_text("two", encoding="utf-8")
    record = file_record(first)
    assert record["bytes"] == 3
    assert record["sha256"] == sha256_file(first)
    tree = sha256_tree(tmp_path)
    assert set(tree) == {"a.txt", "b.txt"}
    assert tree_digest(tree) == sha256_json(tree)
