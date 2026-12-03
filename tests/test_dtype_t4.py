"""A T4 has no bf16 units, so a bf16 request must downgrade with a reason."""

from __future__ import annotations

import types

from mbft.errors import ModelLoadError
from mbft.model_loader import resolve_attn_with_reason, resolve_dtype_with_reason


def _fake_torch(available: bool, bf16: bool) -> types.SimpleNamespace:
    cuda = types.SimpleNamespace(
        is_available=lambda: available, is_bf16_supported=lambda: bf16
    )
    return types.SimpleNamespace(
        cuda=cuda,
        float16="float16",
        bfloat16="bfloat16",
        float32="float32",
    )


def test_dtype_bf16_downgrades_on_turing() -> None:
    dtype, reason = resolve_dtype_with_reason(_fake_torch(True, False), "bfloat16")
    assert dtype == "float16"
    assert reason and "does not support" in reason


def test_dtype_bf16_kept_when_supported() -> None:
    dtype, reason = resolve_dtype_with_reason(_fake_torch(True, True), "bfloat16")
    assert dtype == "bfloat16"
    assert reason is None


def test_dtype_auto_is_float16_on_cuda() -> None:
    assert resolve_dtype_with_reason(_fake_torch(True, False), "auto") == (
        "float16",
        None,
    )


def test_attn_auto_defaults_to_sdpa() -> None:
    attn, reason = resolve_attn_with_reason(_fake_torch(False, False), "auto")
    assert attn == "sdpa"
    assert reason is None


def test_attn_flash_falls_back_to_sdpa() -> None:
    attn, reason = resolve_attn_with_reason(_fake_torch(True, False), "flash_attention_2")
    assert attn == "sdpa"
    assert reason and "flash_attention_2" in reason


def test_attn_flash_kept_when_available() -> None:
    torch_module = _fake_torch(True, True)
    torch_module.flash_attn = types.SimpleNamespace(is_available=lambda: True)
    torch_module.cuda.get_device_capability = lambda: (7, 0)
    attn, reason = resolve_attn_with_reason(torch_module, "flash_attention_2")
    assert attn == "flash_attention_2"
    assert reason is None


def test_attn_unknown_raises() -> None:
    try:
        resolve_attn_with_reason(_fake_torch(False, False), "weird")
    except ModelLoadError:
        return
    raise AssertionError("expected ModelLoadError")
