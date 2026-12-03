"""A kept rejection must not crash the corpus reader."""

from __future__ import annotations

import json

from mbft import corpus


def test_normalize_call_keeps_a_rejection() -> None:
    call = {
        "id": "call-1",
        "type": "function",
        "name": "read",
        "arguments": {},
        "function": {"name": "read", "arguments": {}},
        "arguments_raw": "{not json",
        "parse_status": "error",
        "raw_arguments_available": True,
    }
    normalized = corpus.normalize_call("ep", call)
    assert normalized["name"] == "read"
    assert normalized["arguments"] == {}
    assert normalized["parse_status"] == "error"
    assert normalized["arguments_raw"] == "{not json"
    assert json.dumps(normalized)
