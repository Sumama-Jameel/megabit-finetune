from __future__ import annotations

from mbft.checkpoint import forgetting_check, sha256_file, verify_checkpoint


def test_verify_checkpoint(tmp_path) -> None:
    directory = tmp_path / "weights"
    directory.mkdir()
    (directory / "model.safetensors").write_bytes(b"abc")
    digest = sha256_file(directory / "model.safetensors")
    good = verify_checkpoint(directory, {"model.safetensors": digest})
    assert good["ok"]
    bad = verify_checkpoint(directory, {"model.safetensors": "0" * 64})
    assert not bad["ok"]
    assert "model.safetensors" in bad["mismatches"]


def test_forgetting_check(tmp_path) -> None:
    base = {"legs": {"instruct": {"passed": 30}, "coding": {"passed": 20}}}
    trained = {"legs": {"instruct": {"passed": 29}, "coding": {"passed": 19}}}
    good = forgetting_check(base, trained, ["instruct", "coding"], 2)
    assert good["ok"]
    bad = forgetting_check(base, trained, ["instruct", "coding"], 0)
    assert not bad["ok"]
    assert good["worst_drop"] == 1
