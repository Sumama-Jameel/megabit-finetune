from __future__ import annotations

import json

import pytest

from mbft.errors import ModelLoadError
from mbft.model_loader import ModelSpec, adapter_metadata, resolve_device, resolve_dtype


class _FakeCuda:
    def __init__(self, available: bool) -> None:
        self._available = available

    def is_available(self) -> bool:
        return self._available


class _FakeTorch:
    float16 = "float16"
    bfloat16 = "bfloat16"
    float32 = "float32"

    def __init__(self, available: bool) -> None:
        self.cuda = _FakeCuda(available)


def test_spec_defaults() -> None:
    spec = ModelSpec("base")
    assert spec.revision is None
    assert spec.adapter_path is None
    assert spec.dtype == "auto"


def test_resolve_dtype_and_device() -> None:
    cpu = _FakeTorch(False)
    gpu = _FakeTorch(True)
    assert resolve_dtype(cpu, "auto") == "float32"
    assert resolve_dtype(gpu, "auto") == "float16"
    assert resolve_dtype(cpu, "bfloat16") == "bfloat16"
    assert resolve_device(cpu, "auto") == "cpu"
    assert resolve_device(gpu, "auto") == "cuda"
    with pytest.raises(ModelLoadError):
        resolve_device(cpu, "cuda")
    with pytest.raises(ModelLoadError):
        resolve_dtype(cpu, "int4")


def test_adapter_metadata_checks_base(tmp_path) -> None:
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "base", "peft_type": "LORA"}),
        encoding="utf-8",
    )
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    meta = adapter_metadata(adapter, "base")
    assert meta["peft_type"] == "LORA"
    assert meta["tree_hash"]
    with pytest.raises(ModelLoadError):
        adapter_metadata(adapter, "other")
