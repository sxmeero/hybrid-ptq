"""FP32 hybrid recurrent-state (GDN / Mamba) guards.

Rule: GDN/Mamba recurrent state is ALWAYS FP32. Only attention KV cache may be quantized (q4/q8).
"""

from __future__ import annotations

from typing import Any

import torch

_STATE_EXACT = {
    "recurrent_state",
    "recurrent_states",
    "ssm_state",
    "ssm_states",
    "conv_state",
    "conv_states",
    "recurrent_state_cls",
}


def is_state_name(name: str) -> bool:
    n = name.lower()
    if n.startswith("_"):
        return False
    if n in _STATE_EXACT:
        return True
    return n.endswith("_state") or n.endswith("_states")


def cast_recurrent_to_fp32(obj: Any) -> int:
    """Recursively cast floating recurrent-state tensors to float32. Returns tensors cast."""
    n = 0
    if isinstance(obj, torch.Tensor):
        return 0
    if isinstance(obj, dict):
        for k, v in list(obj.items()):
            if isinstance(v, torch.Tensor):
                if v.is_floating_point() and v.dtype != torch.float32 and is_state_name(str(k)):
                    obj[k] = v.float()
                    n += 1
            else:
                n += cast_recurrent_to_fp32(v)
        return n
    if isinstance(obj, list):
        for i, v in enumerate(obj):
            if isinstance(v, torch.Tensor):
                if v.is_floating_point() and v.dtype != torch.float32:
                    obj[i] = v.float()
                    n += 1
            else:
                n += cast_recurrent_to_fp32(v)
        return n
    if isinstance(obj, tuple):
        return sum(cast_recurrent_to_fp32(v) for v in obj)
    if hasattr(obj, "__dict__"):
        for k, v in list(vars(obj).items()):
            if isinstance(v, torch.Tensor):
                if v.is_floating_point() and v.dtype != torch.float32 and is_state_name(k):
                    setattr(obj, k, v.float())
                    n += 1
            elif isinstance(v, (dict, list, tuple)) or hasattr(v, "__dict__"):
                if is_state_name(k):
                    n += cast_recurrent_to_fp32(v)
        return n
    return n


def inspect_recurrent_dtypes(obj: Any, prefix: str = "") -> dict[str, str]:
    out: dict[str, str] = {}
    if isinstance(obj, torch.Tensor):
        return out
    if isinstance(obj, dict):
        for k, v in obj.items():
            name = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, torch.Tensor):
                if v.is_floating_point() and is_state_name(str(k)):
                    out[name] = str(v.dtype)
            else:
                out.update(inspect_recurrent_dtypes(v, name))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out.update(inspect_recurrent_dtypes(v, f"{prefix}[{i}]"))
    elif hasattr(obj, "__dict__"):
        for k, v in vars(obj).items():
            name = f"{prefix}.{k}" if prefix else k
            if isinstance(v, torch.Tensor):
                if v.is_floating_point() and is_state_name(k):
                    out[name] = str(v.dtype)
            elif is_state_name(k) and isinstance(v, (dict, list, tuple)):
                out.update(inspect_recurrent_dtypes(v, name))
    return out


def assert_recurrent_fp32(obj: Any, context: str = "") -> dict[str, str]:
    dtypes = inspect_recurrent_dtypes(obj)
    bad = {k: v for k, v in dtypes.items() if v != "torch.float32"}
    if bad:
        raise AssertionError(
            f"non-FP32 recurrent state {context}: {bad}. Use Cache(recurrent_dtype=torch.float)."
        )
    return dtypes


def patch_hf_gdn_fp32(model: torch.nn.Module) -> dict:
    """Enforce FP32 recurrent state on a HF model/cache."""
    info = {"config_patched": False, "tensors_cast": 0, "hooked": 0}
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "mamba_ssm_dtype"):
        cfg.mamba_ssm_dtype = "float32"
        info["config_patched"] = True
    info["tensors_cast"] += cast_recurrent_to_fp32(model)

    def hook(mod, _inp, out):
        cast_recurrent_to_fp32(mod)
        if isinstance(out, (tuple, list, dict)):
            cast_recurrent_to_fp32(out)

    for _name, mod in model.named_modules():
        if any(is_state_name(a) for a in vars(mod).keys()):
            mod.register_forward_hook(hook)
            info["hooked"] += 1
    return info


def exllamav3_cache_kwargs(kv_bits: int | None = None) -> dict:
    """ExLlamaV3 Cache kwargs with FP32 recurrent state and optional attention KV quant."""
    kwargs: dict = {"recurrent_dtype": torch.float}
    if kv_bits is not None:
        if int(kv_bits) not in (4, 8):
            raise ValueError(f"attention KV bits must be 4 or 8, got {kv_bits}")
        from exllamav3.cache import CacheLayer_quant

        kwargs["layer_type"] = CacheLayer_quant
        kwargs["k_bits"] = int(kv_bits)
        kwargs["v_bits"] = int(kv_bits)
    return kwargs


def inspect_exllamav3_cache(cache: Any) -> dict[str, str]:
    """Collect stored GDN/Mamba recurrent_state dtypes from an ExLlamaV3 Cache."""
    out: dict[str, str] = {}
    layers = getattr(cache, "recurrent_layers", None)
    if not isinstance(layers, dict):
        return out
    for n, (inst, ls) in enumerate(layers.items()):
        rs = getattr(ls, "recurrent_state", None)
        if isinstance(rs, torch.Tensor):
            mod = getattr(inst, "module", inst)
            name = type(inst).__name__
            idx = getattr(inst, "layer_idx", getattr(mod, "layer_idx", None))
            key = f"{name}[{idx}]" if idx is not None else f"{name}#{n}"
            out[key] = str(rs.dtype)
    return out


def assert_exllamav3_cache_fp32(cache: Any, context: str = "") -> dict[str, str]:
    dtypes = inspect_exllamav3_cache(cache)
    if not dtypes:
        raise AssertionError(
            f"no ExLlamaV3 recurrent_state tensors found in cache {context}; "
            "hybrid model cache not allocated?"
        )
    bad = {k: v for k, v in dtypes.items() if v != "torch.float32"}
    if bad:
        raise AssertionError(
            f"non-FP32 ExLlamaV3 recurrent_state {context}: {bad}. "
            "Use Cache(recurrent_dtype=torch.float)."
        )
    return dtypes
