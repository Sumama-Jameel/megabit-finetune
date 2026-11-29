from __future__ import annotations

import json

import pytest

from mbft.eval_run import compare
from mbft.protocol import Protocol


def test_compare_accepts_same_protocol() -> None:
    p = Protocol().hash()
    base = {"protocol_hash": p, "legs": {"instruct": {"passed": 10}}}
    trained = {"protocol_hash": p, "legs": {"instruct": {"passed": 12}}}
    result = compare(base, trained)
    assert result["comparable"] is True
    assert result["deltas"]["instruct"]["delta"] == 2


def test_compare_rejects_protocol_mismatch() -> None:
    a = {"protocol_hash": Protocol().hash(), "legs": {}}
    b = {"protocol_hash": Protocol(max_len=128).hash(), "legs": {}}
    with pytest.raises(ValueError):
        compare(a, b)
