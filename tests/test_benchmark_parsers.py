from __future__ import annotations

import json

from mbft.benchmarks.base import benchmark_fingerprint
from mbft.benchmarks.evalplus import _find_output as find_evalplus_output
from mbft.benchmarks.evalplus import _four_way_average as evalplus_four_way_average
from mbft.benchmarks.evalplus import _parse as parse_evalplus
from mbft.benchmarks.livecodebench import _parse as parse_lcb


def test_evalplus_has_no_fake_counts(tmp_path) -> None:
    path = tmp_path / "evalplus.json"
    path.write_text(
        json.dumps({"pass_at_k": {"plus": {"pass@1": 0.5}}, "eval": {}}),
        encoding="utf-8",
    )
    metrics, total, passed, release, derived = parse_evalplus(path)
    assert metrics["plus_pass_at_1"] == 0.5
    assert total == 0
    assert passed == 0
    assert derived is True


def test_evalplus_counts_tasks(tmp_path) -> None:
    path = tmp_path / "evalplus.json"
    path.write_text(
        json.dumps(
            {"eval": {"a": [{"plus_status": "pass"}], "b": [{"plus_status": "fail"}]}}
        ),
        encoding="utf-8",
    )
    _, total, passed, _, derived = parse_evalplus(path)
    assert total == 2
    assert passed == 1
    assert derived is False


def test_evalplus_finds_auto_named_output(tmp_path) -> None:
    nested = tmp_path / "evalplus_results" / "humaneval"
    nested.mkdir(parents=True)
    expected = nested / "model_eval_results.json"
    expected.write_text("{}", encoding="utf-8")
    assert find_evalplus_output(tmp_path) == expected


def test_evalplus_four_way_average() -> None:
    metrics = {
        "humaneval_base_pass_at_1": 0.5,
        "humaneval_plus_pass_at_1": 0.4,
        "mbpp_base_pass_at_1": 0.3,
        "mbpp_plus_pass_at_1": 0.2,
    }
    assert evalplus_four_way_average(metrics) == 35.0


def test_lcb_requires_all_graded_cases(tmp_path) -> None:
    root = tmp_path / "output" / "mbft-local"
    root.mkdir(parents=True)
    (root / "run_eval.json").write_text(
        json.dumps({"pass@1": 0.5, "release_version": "release_v6"}),
        encoding="utf-8",
    )
    (root / "run_eval_all.json").write_text(
        json.dumps(
            [
                {"graded_list": [True, True]},
                {"graded_list": [True, False]},
            ]
        ),
        encoding="utf-8",
    )
    metrics, total, passed, derived, release, hashes = parse_lcb(tmp_path)
    assert total == 2
    assert passed == 1
    assert derived is False
    assert release == "release_v6"
    assert len(hashes) == 2


def test_fingerprint_includes_image_digest() -> None:
    settings = {"enabled": True, "docker_image": "repo:tag", "image_digest": ""}
    first = benchmark_fingerprint(
        name="evalplus",
        dataset="humaneval",
        release=None,
        package_version="1",
        settings=settings,
        image_digest="sha256:" + "a" * 64,
    )
    second = benchmark_fingerprint(
        name="evalplus",
        dataset="humaneval",
        release=None,
        package_version="1",
        settings=settings,
        image_digest="sha256:" + "b" * 64,
    )
    assert first != second
