from __future__ import annotations

import types

from mbft.leakage import audit


def _episode(episode_id: str, text: str = "hello", label: str = "clean", **metadata):
    return types.SimpleNamespace(
        id=episode_id,
        label=label,
        messages=[{"role": "user", "content": text}],
        metadata=metadata,
    )


def test_clean_split_passes() -> None:
    episodes = [_episode("a"), _episode("b")]
    payload = audit(episodes, {"train": ["a"], "eval": ["b"], "val": []})
    assert payload["ok"] is True
    assert payload["problems"] == []
    assert payload["episodes_scanned"] == 1


def test_overlap_is_reported() -> None:
    payload = audit([_episode("a")], {"train": ["a"], "eval": ["a"]})
    assert payload["ok"] is False
    assert payload["problems"][0]["kind"] == "split_overlap"


def test_research_only_in_train_is_reported() -> None:
    payload = audit(
        [_episode("a", label="research_only")], {"train": ["a"], "eval": []}
    )
    assert payload["problems"][0]["kind"] == "research_in_train"


def test_hidden_patch_in_train_is_reported() -> None:
    episodes = [
        _episode("a", text="the fix is assert foo() == 1"),
        _episode("b", text="unrelated", test_patch="assert foo() == 1"),
    ]
    payload = audit(episodes, {"train": ["a"], "eval": ["b"]})
    assert any(item["kind"] == "hidden_string_in_train"
               for item in payload["problems"])


def test_fixture_prompt_in_train_is_reported() -> None:
    episodes = [_episode("a", text="What is 2+2?")]
    payload = audit(
        episodes,
        {"train": ["a"], "eval": []},
        {"notool": [{"prompt": "What is 2+2?"}]},
    )
    assert any(item["kind"] == "fixture_prompt_in_train"
               for item in payload["problems"])
