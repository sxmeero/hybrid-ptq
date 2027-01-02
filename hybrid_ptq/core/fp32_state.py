"""FP32 hybrid recurrent-state (GDN / Mamba) guards.

Rule: GDN/Mamba recurrent state is ALWAYS FP32. Only attention KV cache may be quantized (q4/q8).
"""

from __future__ import annotations

from typing import Any

_STATE_EXACT = {
    "recurrent_state",
    "recurrent_states",
    "ssm_state",
    "ssm_states",
    "conv_state",
    "conv_states",
    "recurrent_state_cls",
}

_GDN_MODULE_HINTS = ("linear_attn", "mamba", "gdn", "deltanet")


def is_state_name(name: str) -> bool:
    n = name.lower()
    if n.startswith("__"):
        return False
    stripped = n.lstrip("_")
    if not stripped:
        return False
    if stripped in _STATE_EXACT:
        return True
    return stripped.endswith("_state") or stripped.endswith("_states")


_CONTAINER_ATTRS = ("layers", "layer_caches", "cache_layers")


def cast_recurrent_to_fp32(obj: Any, in_state: bool = False, _seen: set[int] | None = None) -> int:
    """Recursively cast floating recurrent-state tensors to float32. Returns tensors cast."""
    import torch

    if _seen is None:
        _seen = set()
    n = 0
    if isinstance(obj, torch.Tensor) or obj is None:
        return 0
    obj_id = id(obj)
    if obj_id in _seen:
        return 0
    _seen.add(obj_id)
    if isinstance(obj, dict):
        for k, v in list(obj.items()):
            child_state = in_state or is_state_name(str(k))
            if isinstance(v, torch.Tensor):
                if v.is_floating_point() and v.dtype != torch.float32 and child_state:
                    obj[k] = v.float()
                    n += 1
            else:
                n += cast_recurrent_to_fp32(v, in_state=child_state, _seen=_seen)
        return n
    if isinstance(obj, list):
        for i, v in enumerate(obj):
            if isinstance(v, torch.Tensor):
                if in_state and v.is_floating_point() and v.dtype != torch.float32:
                    obj[i] = v.float()
                    n += 1
            else:
                n += cast_recurrent_to_fp32(v, in_state=in_state, _seen=_seen)
        return n
    if isinstance(obj, tuple):
        return sum(cast_recurrent_to_fp32(v, in_state=in_state, _seen=_seen) for v in obj)
    if hasattr(obj, "__dict__"):
        for k, v in list(vars(obj).items()):
            child_state = in_state or is_state_name(k)
            if isinstance(v, torch.Tensor):
                if v.is_floating_point() and v.dtype != torch.float32 and child_state:
                    setattr(obj, k, v.float())
                    n += 1
            elif isinstance(v, (dict, list, tuple)) or hasattr(v, "__dict__"):
                if child_state:
                    n += cast_recurrent_to_fp32(v, in_state=True, _seen=_seen)
                elif k in _CONTAINER_ATTRS:
                    n += cast_recurrent_to_fp32(v, in_state=False, _seen=_seen)
        return n
    return n


def inspect_recurrent_dtypes(
    obj: Any, prefix: str = "", in_state: bool = False, _seen: set[int] | None = None
) -> dict[str, str]:
    import torch

    if _seen is None:
        _seen = set()
    out: dict[str, str] = {}
    if isinstance(obj, torch.Tensor) or obj is None:
        return out
    obj_id = id(obj)
    if obj_id in _seen:
        return out
    _seen.add(obj_id)
    if isinstance(obj, dict):
        for k, v in obj.items():
            name = f"{prefix}.{k}" if prefix else str(k)
            child_state = in_state or is_state_name(str(k))
            if isinstance(v, torch.Tensor):
                if v.is_floating_point() and child_state:
                    out[name] = str(v.dtype)
            else:
                out.update(inspect_recurrent_dtypes(v, name, in_state=child_state, _seen=_seen))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            item_name = f"{prefix}[{i}]"
            if isinstance(v, torch.Tensor):
                if in_state and v.is_floating_point():
                    out[item_name] = str(v.dtype)
            else:
                out.update(inspect_recurrent_dtypes(v, item_name, in_state=in_state, _seen=_seen))
    elif hasattr(obj, "__dict__"):
        for k, v in vars(obj).items():
            name = f"{prefix}.{k}" if prefix else k
            child_state = in_state or is_state_name(k)
            if isinstance(v, torch.Tensor):
                if v.is_floating_point() and child_state:
                    out[name] = str(v.dtype)
            elif child_state and (isinstance(v, (dict, list, tuple)) or hasattr(v, "__dict__")):
                out.update(inspect_recurrent_dtypes(v, name, in_state=True, _seen=_seen))
            elif k in _CONTAINER_ATTRS and (
                isinstance(v, (dict, list, tuple)) or hasattr(v, "__dict__")
            ):
                out.update(inspect_recurrent_dtypes(v, name, in_state=False, _seen=_seen))
    return out


def assert_recurrent_fp32(
    obj: Any, context: str = "", require_nonempty: bool = True
) -> dict[str, str]:
    dtypes = inspect_recurrent_dtypes(obj)
    if require_nonempty and not dtypes:
        raise AssertionError(
            f"no recurrent state tensors found {context}; expected FP32 recurrent state."
        )
    bad = {k: v for k, v in dtypes.items() if v != "torch.float32"}
    if bad:
        raise AssertionError(
            f"non-FP32 recurrent state {context}: {bad}. Use Cache(recurrent_dtype=torch.float)."
        )
    return dtypes


def patch_hf_gdn_fp32(model: Any) -> dict:
    """Enforce FP32 recurrent state on a HF model/cache (incl. nested text_config/llm_config)."""
    info: dict[str, Any] = {
        "config_patched": False,
        "patched_configs": [],
        "tensors_cast": 0,
        "hooked": 0,
    }
    cfg = getattr(model, "config", None)
    if cfg is not None:
        targets = [("config", cfg)]
        for sub_name in ("text_config", "llm_config"):
            sub_cfg = getattr(cfg, sub_name, None)
            if sub_cfg is not None:
                targets.append((f"config.{sub_name}", sub_cfg))
        for path_name, obj in targets:
            for attr in ("mamba_ssm_dtype", "mamba_ssm_cache_dtype"):
                if hasattr(obj, attr):
                    setattr(obj, attr, "float32")
                    info["config_patched"] = True
                    info["patched_configs"].append(f"{path_name}.{attr}")
    info["tensors_cast"] += cast_recurrent_to_fp32(model)

    def hook(mod, _inp, out):
        cast_recurrent_to_fp32(mod)
        if isinstance(out, (tuple, list, dict)):
            cast_recurrent_to_fp32(out)

    for mod_name, mod in model.named_modules():
        info["tensors_cast"] += cast_recurrent_to_fp32(mod)
        has_state_attr = any(is_state_name(a) for a in vars(mod).keys())
        cls_name = type(mod).__name__.lower()
        name_l = str(mod_name).lower()
        name_match = any(h in cls_name or h in name_l for h in _GDN_MODULE_HINTS)
        if has_state_attr or name_match:
            mod.register_forward_hook(hook)
            info["hooked"] += 1
    return info


def exllamav3_cache_kwargs(kv_bits: int | None = None) -> dict:
    """ExLlamaV3 Cache kwargs with FP32 recurrent state and optional attention KV quant."""
    import torch

    kwargs: dict = {"recurrent_dtype": torch.float}
    if kv_bits is not None:
        if int(kv_bits) not in (4, 8):
            raise ValueError(f"attention KV bits must be 4 or 8, got {kv_bits}")
        from exllamav3.cache import CacheLayer_quant

        kwargs["layer_type"] = CacheLayer_quant
        kwargs["k_bits"] = int(kv_bits)
        kwargs["v_bits"] = int(kv_bits)
    return kwargs


def inspect_exllamav3_cache(cache: Any, include_conv: bool = False) -> dict[str, str]:
    """Collect stored GDN/Mamba recurrent/ssm state dtypes from an ExLlamaV3 Cache.

    Stock ExLlamaV3 stores GDN/ShortConv ``conv_state`` ring buffers in activation dtype
    (BF16/FP16) regardless of ``Cache(recurrent_dtype=torch.float)``, while ``recurrent_state``
    and ``ssm_state`` hold the recurrent matrix governed by ``recurrent_dtype``. Set
    ``include_conv=True`` for diagnostic reporting of ``conv_state`` alongside recurrent states.
    """
    import torch

    out: dict[str, str] = {}
    layers = getattr(cache, "recurrent_layers", None)
    if not isinstance(layers, dict):
        return out
    attrs = (
        ("recurrent_state", "ssm_state", "conv_state")
        if include_conv
        else (
            "recurrent_state",
            "ssm_state",
        )
    )
    for n, (inst, ls) in enumerate(layers.items()):
        mod = getattr(inst, "module", inst)
        name = type(inst).__name__
        idx = getattr(inst, "layer_idx", getattr(mod, "layer_idx", None))
        base_key = f"{name}[{idx}]" if idx is not None else f"{name}#{n}"
        for attr in attrs:
            st = getattr(ls, attr, None)
            if isinstance(st, torch.Tensor):
                key = base_key if attr == "recurrent_state" else f"{base_key}.{attr}"
                out[key] = str(st.dtype)
    return out


def assert_exllamav3_cache_fp32(cache: Any, context: str = "") -> dict[str, str]:
    dtypes = inspect_exllamav3_cache(cache, include_conv=False)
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
