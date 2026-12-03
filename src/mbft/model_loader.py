"""Real base, adapter, and merged model loading with provenance."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .errors import ModelLoadError
from .hashing import sha256_tree, tree_digest


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    revision: str | None = None
    adapter_path: str | None = None
    dtype: str = "auto"
    device: str = "auto"
    trust_remote_code: bool = False
    local_files_only: bool = False
    lineage_base_id: str | None = None
    lineage_base_revision: str | None = None


@dataclass
class LoadedModel:
    model: Any
    tokenizer: Any
    metadata: dict[str, Any]


def bf16_supported(torch_module: Any) -> bool:
    """True only when the device and build actually support bfloat16.

    T4 and other Turing cards report CUDA support but have no bf16 units.
    Asking for bf16 there either raises or silently falls back, which is why
    the resolved dtype is recorded rather than assumed.
    """
    checker = getattr(getattr(torch_module, "cuda", None),
                      "is_bf16_supported", None)
    if checker is None:
        return False
    try:
        return bool(checker())
    except Exception:  # noqa: BLE001 - a probe must never crash a load
        return False


def resolve_dtype(torch_module: Any, dtype: str) -> Any:
    return resolve_dtype_with_reason(torch_module, dtype)[0]


def resolve_dtype_with_reason(torch_module: Any, dtype: str) -> tuple[Any, str | None]:
    """Resolve a dtype and say why it changed, if it did.

    A requested dtype that the device cannot run is downgraded, never
    silently accepted: the second element is the recorded reason.
    """
    if dtype == "auto":
        if torch_module.cuda.is_available():
            return torch_module.float16, None
        return torch_module.float32, None
    if dtype == "float16":
        return torch_module.float16, None
    if dtype == "bfloat16":
        if not torch_module.cuda.is_available() or bf16_supported(torch_module):
            return torch_module.bfloat16, None
        return (torch_module.float16,
                "bfloat16 requested but the CUDA device does not support it")
    if dtype == "float32":
        return torch_module.float32, None
    raise ModelLoadError(f"unsupported dtype: {dtype}")


def resolve_device(torch_module: Any, device: str) -> str:
    if device == "auto":
        return "cuda" if torch_module.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch_module.cuda.is_available():
        raise ModelLoadError("cuda requested but not available")
    return device


def adapter_metadata(adapter_path: str | Path, base_id: str | None = None) -> dict[str, Any]:
    path = Path(adapter_path)
    if not path.is_dir():
        raise ModelLoadError(f"adapter directory not found: {path}")
    config_path = path / "adapter_config.json"
    if not config_path.is_file():
        raise ModelLoadError(f"adapter_config.json not found: {config_path}")
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ModelLoadError(f"cannot parse adapter config: {exc}") from exc
    declared = config.get("base_model_name_or_path")
    if base_id and declared and declared != base_id:
        raise ModelLoadError(
            f"adapter base mismatch: adapter says {declared!r}, requested {base_id!r}"
        )
    tree = sha256_tree(path)
    return {
        "path": str(path),
        "base_model_name_or_path": declared,
        "peft_type": config.get("peft_type"),
        "tree": tree,
        "tree_hash": tree_digest(tree),
    }


def load_tokenizer(spec: ModelSpec) -> Any:
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(
            spec.model_id,
            revision=spec.revision,
            trust_remote_code=spec.trust_remote_code,
            local_files_only=spec.local_files_only,
        )
    except Exception as exc:
        raise ModelLoadError(f"cannot load tokenizer {spec.model_id}: {exc}") from exc


def load_model(spec: ModelSpec) -> LoadedModel:
    try:
        import torch
        from transformers import AutoModelForCausalLM
    except Exception as exc:
        raise ModelLoadError(f"model dependencies unavailable: {exc}") from exc

    tokenizer = load_tokenizer(spec)
    dtype, dtype_reason = resolve_dtype_with_reason(torch, spec.dtype)
    device = resolve_device(torch, spec.device)
    kwargs: dict[str, Any] = {
        "torch_dtype": dtype,
        "trust_remote_code": spec.trust_remote_code,
        "local_files_only": spec.local_files_only,
    }
    if spec.revision:
        kwargs["revision"] = spec.revision
    try:
        model: Any = AutoModelForCausalLM.from_pretrained(spec.model_id, **kwargs)
        model.to(device)
        model.eval()
    except Exception as exc:
        raise ModelLoadError(f"cannot load model {spec.model_id}: {exc}") from exc

    adapter: dict[str, Any] | None = None
    if spec.adapter_path:
        try:
            from peft import PeftModel
        except Exception as exc:
            raise ModelLoadError(f"peft unavailable: {exc}") from exc
        adapter = adapter_metadata(spec.adapter_path, spec.model_id)
        try:
            model = PeftModel.from_pretrained(model, spec.adapter_path)
            model.to(device)
            model.eval()
        except Exception as exc:
            raise ModelLoadError(f"cannot load adapter {spec.adapter_path}: {exc}") from exc

    kind = "adapter" if adapter else "base"
    metadata = {
        "kind": kind,
        "id": spec.model_id,
        "revision": spec.revision,
        "revision_pinned": bool(spec.revision),
        "adapter": adapter,
        "dtype": spec.dtype,
        "dtype_requested": spec.dtype,
        "dtype_resolved": str(dtype).replace("torch.", ""),
        "dtype_downgrade_reason": dtype_reason,
        "device": device,
        "lineage": {
            "base_id": spec.lineage_base_id or spec.model_id,
            "base_revision": (
                spec.lineage_base_revision if spec.lineage_base_id else spec.revision
            ),
            "adapter_tree_hash": (adapter or {}).get("tree_hash"),
            "loaded_path": spec.model_id,
        },
    }
    return LoadedModel(model=model, tokenizer=tokenizer, metadata=metadata)
