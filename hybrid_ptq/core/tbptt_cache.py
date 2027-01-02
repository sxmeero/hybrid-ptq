"""Immutable, checkpoint-recompute-safe boundary cache for warm-state chunked TBPTT.

Standard Hugging Face Transformers ``use_cache=True`` mutates ``DynamicCache`` /
``HybridCache`` in place and is therefore unsafe with ``gradient_checkpointing=True``:
during backward recompute, PyTorch re-executes checkpointed layers and mutates the
cache a second time, corrupting KV and recurrent states.

This module provides:
- ``BoundarySnapshot``: frozen, detached snapshot of all 5 boundary states at ``past_len``
  (FP32 GDN/Mamba-2 recurrent states ``S_t``, GDN/Mamba-2 ``conv1d`` trailing state,
  Layer-2 PLE ``conv1d`` trailing state, attention KV + QSA 4:1 indexer key caches, and
  real trailing token IDs for PLE n-gram lookup).
- ``SnapshotHybridCache``: non-mutating cache wrapper whose read/combine methods never
  modify ``self.snapshot`` in place and remain bitwise invariant across recompute.
- ``snapshot_from_hf_cache``: version-tolerant extractor across Transformers 4.x/5.x and
  dict/mock caches.
- ``extract_ple_history``, ``plan_tbptt_chunks``, ``phase_schedule_for_step``: chunk
  planning and exact PLE prefix history helpers for single-24GB-GPU warm-state TBPTT.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch
    import torch.nn as nn


def _torch():
    import torch

    return torch


def _nn():
    import torch.nn as nn

    return nn


__all__ = [
    "allow_snapshot_cache_with_checkpointing",
    "BoundarySnapshot",
    "SnapshotHybridCache",
    "extract_ple_history",
    "phase_schedule_for_step",
    "plan_tbptt_chunks",
    "snapshot_from_hf_cache",
]


def _require_int_ge(value: Any, minimum: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_tensor(value: Any, name: str) -> torch.Tensor:
    torch = _torch()
    if not isinstance(value, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor, got {type(value).__name__}")
    return value


def _tensor_digest(tensor: torch.Tensor) -> str:
    """Compute a SHA-256 hex digest covering shape, dtype, and raw bitwise bytes."""
    torch = _torch()
    h = hashlib.sha256()
    h.update(f"{tuple(tensor.shape)}|{tensor.dtype}|".encode("ascii"))
    cpu_t = tensor.detach().to(device="cpu").contiguous()
    if cpu_t.numel() > 0:
        if cpu_t.is_complex():
            raw_u8 = torch.view_as_real(cpu_t).reshape(-1).view(torch.uint8)
        else:
            raw_u8 = cpu_t.reshape(-1).view(torch.uint8)
        h.update(raw_u8.numpy().tobytes())
    return h.hexdigest()


def _clone_recurrent_fp32(tensor: torch.Tensor, label: str) -> torch.Tensor:
    torch = _torch()
    t = _require_tensor(tensor, label)
    if not t.is_floating_point():
        raise ValueError(f"recurrent state {label} must be floating-point, got {t.dtype}")
    out = t.detach().to(dtype=torch.float32).clone()
    if not bool(torch.isfinite(out).all().item()):
        raise ValueError(f"non-finite recurrent state {label}: contains NaN or Inf")
    return out


def _clone_detached(tensor: torch.Tensor, label: str) -> torch.Tensor:
    return _require_tensor(tensor, label).detach().clone()


def _normalize_token_ids(tensor: torch.Tensor, label: str) -> torch.Tensor:
    torch = _torch()
    t = _require_tensor(tensor, label)
    if t.is_floating_point() or t.is_complex() or t.dtype == torch.bool:
        raise ValueError(f"{label} must have an integer token-id dtype, got {t.dtype}")
    if t.ndim == 1:
        t = t.unsqueeze(0)
    elif t.ndim != 2:
        raise ValueError(f"{label} must be 1D [T] or 2D [B, T], got shape {tuple(t.shape)}")
    return t.detach().to(device="cpu", dtype=torch.int64).clone()


def _normalize_layer_dict(
    raw: Mapping[int, torch.Tensor] | None,
    name: str,
    *,
    force_fp32_finite: bool = False,
) -> dict[int, torch.Tensor]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"{name} must be a mapping of layer_idx -> Tensor, got {type(raw).__name__}"
        )
    out: dict[int, torch.Tensor] = {}
    for k, v in raw.items():
        idx = _require_int_ge(k, 0, f"{name} layer index")
        if force_fp32_finite:
            out[idx] = _clone_recurrent_fp32(v, f"{name}[{idx}]")
        else:
            out[idx] = _clone_detached(v, f"{name}[{idx}]")
    return out


def _normalize_state_slot_dict(
    raw: Mapping[tuple[int, int], torch.Tensor] | None,
    name: str,
    *,
    force_fp32_finite: bool = False,
) -> dict[tuple[int, int], torch.Tensor]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"{name} must be a mapping of (layer_idx, state_idx) -> Tensor, "
            f"got {type(raw).__name__}"
        )
    out: dict[tuple[int, int], torch.Tensor] = {}
    for k, v in raw.items():
        if not isinstance(k, tuple) or len(k) != 2:
            raise ValueError(f"{name} key must be (layer_idx, state_idx), got {k!r}")
        li = _require_int_ge(k[0], 0, f"{name} layer_idx")
        si = _require_int_ge(k[1], 0, f"{name} state_idx")
        if force_fp32_finite:
            out[(li, si)] = _clone_recurrent_fp32(v, f"{name}[({li}, {si})]")
        else:
            out[(li, si)] = _clone_detached(v, f"{name}[({li}, {si})]")
    return out


def _slice_trailing_ids(
    trailing_input_ids: torch.Tensor, context_len: int, label: str
) -> torch.Tensor | None:
    ctx = _require_int_ge(context_len, 0, "ple_context_len")
    if ctx == 0:
        return None
    ids = _normalize_token_ids(trailing_input_ids, label)
    if ids.shape[1] < ctx:
        raise ValueError(
            f"{label} has length {ids.shape[1]}, fewer than required ple_context_len={ctx}"
        )
    return ids[:, -ctx:].contiguous().clone()


def _attr_or_item(obj: Any, key: str) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key)
    return getattr(obj, key, None)


def _extract_tensor_map_from_container(obj: Any, name: str) -> dict[int, torch.Tensor]:
    if obj is None:
        return {}
    out: dict[int, torch.Tensor] = {}
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if v is None:
                continue
            if isinstance(k, str) and k.isdigit():
                idx = int(k)
            else:
                idx = _require_int_ge(k, 0, f"{name} layer index")
            out[idx] = _require_tensor(v, f"{name}[{idx}]")
        return out
    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)):
        for idx, v in enumerate(obj):
            if v is None:
                continue
            out[idx] = _require_tensor(v, f"{name}[{idx}]")
        return out
    raise ValueError(f"unsupported container type for {name}: {type(obj).__name__}")


def _extract_optional_single_tensor(obj: Any, name: str) -> torch.Tensor | None:
    torch = _torch()
    if obj is None:
        return None
    if isinstance(obj, torch.Tensor):
        return obj
    if isinstance(obj, Mapping):
        items = [(k, v) for k, v in obj.items() if v is not None]
        if not items:
            return None
        if len(items) > 1:
            raise ValueError(f"{name} contains multiple tensors ({len(items)}); expected at most 1")
        return _require_tensor(items[0][1], f"{name}[{items[0][0]}]")
    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes)):
        items = [(i, v) for i, v in enumerate(obj) if v is not None]
        if not items:
            return None
        if len(items) > 1:
            raise ValueError(f"{name} contains multiple tensors ({len(items)}); expected at most 1")
        return _require_tensor(items[0][1], f"{name}[{items[0][0]}]")
    raise ValueError(f"unsupported type for {name}: {type(obj).__name__}")


def _extract_indexed_states(raw: Any, label: str) -> dict[int, torch.Tensor]:
    """Extract ``{state_idx: Tensor}`` from HF 5.x dicts, sequences, or single tensors."""
    torch = _torch()
    out: dict[int, torch.Tensor] = {}
    if raw is None:
        return out
    if isinstance(raw, torch.Tensor):
        out[0] = raw
        return out
    if isinstance(raw, Mapping):
        for k, v in raw.items():
            if v is None:
                continue
            s_idx = int(k) if (isinstance(k, str) and k.isdigit()) else _require_int_ge(k, 0, label)
            out[s_idx] = _require_tensor(v, f"{label}[{s_idx}]")
        return out
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        for s_idx, v in enumerate(raw):
            if v is None:
                continue
            out[s_idx] = _require_tensor(v, f"{label}[{s_idx}]")
        return out
    return out


def _extract_from_layers(
    layers: Any,
) -> tuple[
    dict[int, torch.Tensor],
    dict[int, torch.Tensor],
    dict[int, torch.Tensor],
    dict[int, torch.Tensor],
    dict[int, torch.Tensor],
    dict[tuple[int, int], torch.Tensor],
    dict[tuple[int, int], torch.Tensor],
    dict[int, torch.Tensor],
    dict[int, torch.Tensor],
]:
    """Extract KV, recurrent, conv (all state_idx slots), and QSA indexer/compression states from HF 5.x ``cache.layers``."""
    keys_map: dict[int, torch.Tensor] = {}
    vals_map: dict[int, torch.Tensor] = {}
    rec_map: dict[int, torch.Tensor] = {}
    conv_map: dict[int, torch.Tensor] = {}
    idx_map: dict[int, torch.Tensor] = {}
    extra_rec_map: dict[tuple[int, int], torch.Tensor] = {}
    extra_conv_map: dict[tuple[int, int], torch.Tensor] = {}
    idx_pos_map: dict[int, torch.Tensor] = {}
    comp_tail_map: dict[int, torch.Tensor] = {}
    if not isinstance(layers, Sequence) or isinstance(layers, (str, bytes)):
        return (
            keys_map,
            vals_map,
            rec_map,
            conv_map,
            idx_map,
            extra_rec_map,
            extra_conv_map,
            idx_pos_map,
            comp_tail_map,
        )

    for pos, layer in enumerate(layers):
        if layer is None:
            continue
        raw_idx = _attr_or_item(layer, "layer_idx")
        layer_idx = _require_int_ge(pos if raw_idx is None else raw_idx, 0, "layer.layer_idx")

        k = _attr_or_item(layer, "keys")
        v = _attr_or_item(layer, "values")
        if k is not None:
            keys_map[layer_idx] = _require_tensor(k, f"layers[{layer_idx}].keys")
        if v is not None:
            vals_map[layer_idx] = _require_tensor(v, f"layers[{layer_idx}].values")

        rec_single = _attr_or_item(layer, "recurrent_state")
        if rec_single is None:
            rec_single = _attr_or_item(layer, "ssm_state")
        if rec_single is not None:
            rec_map[layer_idx] = _require_tensor(rec_single, f"layers[{layer_idx}].recurrent_state")
        recs_by_idx = _extract_indexed_states(
            _attr_or_item(layer, "recurrent_states"), f"layers[{layer_idx}].recurrent_states"
        )
        for s_idx, tensor in recs_by_idx.items():
            if s_idx == 0:
                rec_map.setdefault(layer_idx, tensor)
            else:
                extra_rec_map[(layer_idx, s_idx)] = tensor

        conv_single = _attr_or_item(layer, "conv_state")
        if conv_single is not None:
            conv_map[layer_idx] = _require_tensor(conv_single, f"layers[{layer_idx}].conv_state")
        convs_by_idx = _extract_indexed_states(
            _attr_or_item(layer, "conv_states"), f"layers[{layer_idx}].conv_states"
        )
        for s_idx, tensor in convs_by_idx.items():
            if s_idx == 0:
                conv_map.setdefault(layer_idx, tensor)
            else:
                extra_conv_map[(layer_idx, s_idx)] = tensor

        idx_k = _attr_or_item(layer, "indexer_keys")
        if idx_k is None:
            idx_k = _attr_or_item(layer, "indexer_key_cache")
        if idx_k is None:
            comp_states = _attr_or_item(layer, "compressed_states")
            if isinstance(comp_states, Mapping) and comp_states.get("indexer") is not None:
                idx_k = comp_states["indexer"]
        if idx_k is not None:
            idx_map[layer_idx] = _require_tensor(idx_k, f"layers[{layer_idx}].indexer_keys")

        comp_tails = _attr_or_item(layer, "compression_tails")
        if isinstance(comp_tails, Mapping) and comp_tails.get("indexer") is not None:
            comp_tail_map[layer_idx] = _require_tensor(
                comp_tails["indexer"], f"layers[{layer_idx}].compression_tails['indexer']"
            )

        idx_pos = _attr_or_item(layer, "indexer_position_ids")
        if idx_pos is not None:
            idx_pos_map[layer_idx] = _require_tensor(
                idx_pos, f"layers[{layer_idx}].indexer_position_ids"
            )

    return (
        keys_map,
        vals_map,
        rec_map,
        conv_map,
        idx_map,
        extra_rec_map,
        extra_conv_map,
        idx_pos_map,
        comp_tail_map,
    )


@dataclass(frozen=True)
class BoundarySnapshot:
    """Frozen, detached snapshot of all 5 TBPTT boundary states at ``past_len``.

    All ``recurrent_states`` and ``extra_recurrent_states`` tensors are strictly stored as
    finite ``torch.float32`` clones. All tensor fields are detached and cloned on construction
    so subsequent mutations to caller-owned tensors cannot leak into the snapshot.
    """

    recurrent_states: dict[int, torch.Tensor] = field(default_factory=dict)
    conv_states: dict[int, torch.Tensor] = field(default_factory=dict)
    ple_conv_state: torch.Tensor | None = None
    key_cache: dict[int, torch.Tensor] = field(default_factory=dict)
    value_cache: dict[int, torch.Tensor] = field(default_factory=dict)
    indexer_key_cache: dict[int, torch.Tensor] = field(default_factory=dict)
    ple_ngram_prefix_ids: torch.Tensor | None = None
    past_len: int = 0
    indexer_compress_ratio: int = 4
    extra_conv_states: dict[tuple[int, int], torch.Tensor] = field(default_factory=dict)
    extra_recurrent_states: dict[tuple[int, int], torch.Tensor] = field(default_factory=dict)
    indexer_position_ids: dict[int, torch.Tensor] = field(default_factory=dict)
    compression_tails: dict[int, torch.Tensor] = field(default_factory=dict)

    def __post_init__(self) -> None:
        past_len = _require_int_ge(self.past_len, 0, "past_len")
        ratio = _require_int_ge(self.indexer_compress_ratio, 1, "indexer_compress_ratio")
        rec = _normalize_layer_dict(
            self.recurrent_states, "recurrent_states", force_fp32_finite=True
        )
        conv = _normalize_layer_dict(self.conv_states, "conv_states")
        ple_conv = (
            None
            if self.ple_conv_state is None
            else _clone_detached(self.ple_conv_state, "ple_conv_state")
        )
        keys = _normalize_layer_dict(self.key_cache, "key_cache")
        vals = _normalize_layer_dict(self.value_cache, "value_cache")
        if set(keys.keys()) != set(vals.keys()):
            raise ValueError(
                f"key_cache and value_cache layer sets differ: "
                f"keys={sorted(keys.keys())}, values={sorted(vals.keys())}"
            )
        idx_keys = _normalize_layer_dict(self.indexer_key_cache, "indexer_key_cache")
        prefix_ids = (
            None
            if self.ple_ngram_prefix_ids is None
            else _normalize_token_ids(self.ple_ngram_prefix_ids, "ple_ngram_prefix_ids")
        )
        extra_conv = _normalize_state_slot_dict(self.extra_conv_states, "extra_conv_states")
        extra_rec = _normalize_state_slot_dict(
            self.extra_recurrent_states, "extra_recurrent_states", force_fp32_finite=True
        )
        idx_pos = _normalize_layer_dict(self.indexer_position_ids, "indexer_position_ids")
        comp_tails = _normalize_layer_dict(self.compression_tails, "compression_tails")
        object.__setattr__(self, "past_len", past_len)
        object.__setattr__(self, "indexer_compress_ratio", ratio)
        object.__setattr__(self, "recurrent_states", rec)
        object.__setattr__(self, "conv_states", conv)
        object.__setattr__(self, "ple_conv_state", ple_conv)
        object.__setattr__(self, "key_cache", keys)
        object.__setattr__(self, "value_cache", vals)
        object.__setattr__(self, "indexer_key_cache", idx_keys)
        object.__setattr__(self, "ple_ngram_prefix_ids", prefix_ids)
        object.__setattr__(self, "extra_conv_states", extra_conv)
        object.__setattr__(self, "extra_recurrent_states", extra_rec)
        object.__setattr__(self, "indexer_position_ids", idx_pos)
        object.__setattr__(self, "compression_tails", comp_tails)

    def fingerprint(self) -> dict[str, str]:
        """Return SHA-256 hex digests for every boundary tensor and scalar offset."""
        fp: dict[str, str] = {
            "past_len": hashlib.sha256(f"past_len|{self.past_len}".encode("ascii")).hexdigest(),
            "indexer_compress_ratio": hashlib.sha256(
                f"indexer_compress_ratio|{self.indexer_compress_ratio}".encode("ascii")
            ).hexdigest(),
        }
        for idx in sorted(self.recurrent_states):
            fp[f"recurrent_states.{idx}"] = _tensor_digest(self.recurrent_states[idx])
        for idx in sorted(self.conv_states):
            fp[f"conv_states.{idx}"] = _tensor_digest(self.conv_states[idx])
        for li, si in sorted(self.extra_conv_states):
            fp[f"extra_conv_states.{li}.{si}"] = _tensor_digest(self.extra_conv_states[(li, si)])
        for li, si in sorted(self.extra_recurrent_states):
            fp[f"extra_recurrent_states.{li}.{si}"] = _tensor_digest(
                self.extra_recurrent_states[(li, si)]
            )
        if self.ple_conv_state is not None:
            fp["ple_conv_state"] = _tensor_digest(self.ple_conv_state)
        for idx in sorted(self.key_cache):
            fp[f"key_cache.{idx}"] = _tensor_digest(self.key_cache[idx])
        for idx in sorted(self.value_cache):
            fp[f"value_cache.{idx}"] = _tensor_digest(self.value_cache[idx])
        for idx in sorted(self.indexer_key_cache):
            fp[f"indexer_key_cache.{idx}"] = _tensor_digest(self.indexer_key_cache[idx])
        for idx in sorted(self.indexer_position_ids):
            fp[f"indexer_position_ids.{idx}"] = _tensor_digest(self.indexer_position_ids[idx])
        for idx in sorted(self.compression_tails):
            fp[f"compression_tails.{idx}"] = _tensor_digest(self.compression_tails[idx])
        if self.ple_ngram_prefix_ids is not None:
            fp["ple_ngram_prefix_ids"] = _tensor_digest(self.ple_ngram_prefix_ids)
        return fp

    def clone_detached(self) -> BoundarySnapshot:
        """Return a deep detached clone, keeping ``recurrent_states`` strictly FP32."""
        return BoundarySnapshot(
            recurrent_states=self.recurrent_states,
            conv_states=self.conv_states,
            ple_conv_state=self.ple_conv_state,
            key_cache=self.key_cache,
            value_cache=self.value_cache,
            indexer_key_cache=self.indexer_key_cache,
            ple_ngram_prefix_ids=self.ple_ngram_prefix_ids,
            past_len=self.past_len,
            indexer_compress_ratio=self.indexer_compress_ratio,
            extra_conv_states=self.extra_conv_states,
            extra_recurrent_states=self.extra_recurrent_states,
            indexer_position_ids=self.indexer_position_ids,
            compression_tails=self.compression_tails,
        )


def snapshot_from_hf_cache(
    hf_cache: Any,
    *,
    past_len: int | None = None,
    ple_conv_state: torch.Tensor | None = None,
    indexer_key_cache: dict[int, torch.Tensor] | None = None,
    trailing_input_ids: torch.Tensor | None = None,
    ple_context_len: int = 2,
    indexer_compress_ratio: int = 4,
) -> BoundarySnapshot:
    """Extract an immutable ``BoundarySnapshot`` from HF 4.x/5.x or dict/mock caches.

    Supports ``DynamicCache``, ``HybridCache``, ``Qwen3_5DynamicCache``, ``Qwen4DynamicCache``,
    Transformers 5.x ``cache.layers[i]`` (including dict-keyed ``state_idx`` slots ``0/1/2``
    and ``indexer_position_ids``), and plain mapping/mock caches.
    Recurrent states are always upcast to ``torch.float32`` and validated finite.
    """
    if hf_cache is None:
        raise ValueError("hf_cache must not be None")
    ratio = _require_int_ge(indexer_compress_ratio, 1, "indexer_compress_ratio")
    ctx_len = _require_int_ge(ple_context_len, 0, "ple_context_len")

    (
        layer_keys,
        layer_vals,
        layer_rec,
        layer_conv,
        layer_idx_keys,
        layer_extra_rec,
        layer_extra_conv,
        layer_idx_pos,
        layer_comp_tails,
    ) = _extract_from_layers(_attr_or_item(hf_cache, "layers"))

    # Attention KV: prefer non-empty layers (avoids deprecated 5.x properties), fall back to key_cache/value_cache.
    keys = dict(layer_keys)
    vals = dict(layer_vals)
    if not keys and not vals:
        keys = _extract_tensor_map_from_container(_attr_or_item(hf_cache, "key_cache"), "key_cache")
        vals = _extract_tensor_map_from_container(
            _attr_or_item(hf_cache, "value_cache"), "value_cache"
        )
    else:
        raw_kc = _attr_or_item(hf_cache, "key_cache")
        raw_vc = _attr_or_item(hf_cache, "value_cache")
        if raw_kc is not None:
            for k, v in _extract_tensor_map_from_container(raw_kc, "key_cache").items():
                keys.setdefault(k, v)
        if raw_vc is not None:
            for k, v in _extract_tensor_map_from_container(raw_vc, "value_cache").items():
                vals.setdefault(k, v)

    # Recurrent states: top-level recurrent_states / ssm_states, then per-layer fallback.
    rec: dict[int, torch.Tensor] = {}
    for attr in ("recurrent_states", "ssm_states"):
        for k, v in _extract_tensor_map_from_container(_attr_or_item(hf_cache, attr), attr).items():
            rec.setdefault(k, v)
    for k, v in layer_rec.items():
        rec.setdefault(k, v)

    # Conv states: top-level conv_states, then per-layer fallback.
    conv = _extract_tensor_map_from_container(_attr_or_item(hf_cache, "conv_states"), "conv_states")
    for k, v in layer_conv.items():
        conv.setdefault(k, v)

    # PLE conv state: explicit arg overrides cache attribute, else mirror single state_idx=1 slot.
    resolved_ple_conv = ple_conv_state
    if resolved_ple_conv is None:
        resolved_ple_conv = _extract_optional_single_tensor(
            _attr_or_item(hf_cache, "ple_conv_state"), "ple_conv_state"
        )
    if resolved_ple_conv is None:
        resolved_ple_conv = _extract_optional_single_tensor(
            _attr_or_item(hf_cache, "ple_conv_states"), "ple_conv_states"
        )
    if resolved_ple_conv is None:
        ple_slots = [v for (_li, si), v in sorted(layer_extra_conv.items()) if si == 1]
        if len(ple_slots) == 1:
            resolved_ple_conv = ple_slots[0]

    # QSA indexer keys: explicit arg overrides cache attribute and per-layer fields.
    resolved_idx_keys: dict[int, torch.Tensor]
    if indexer_key_cache is not None:
        resolved_idx_keys = _extract_tensor_map_from_container(
            indexer_key_cache, "indexer_key_cache"
        )
    else:
        resolved_idx_keys = {}
        for attr in ("indexer_key_cache", "indexer_keys"):
            for k, v in _extract_tensor_map_from_container(
                _attr_or_item(hf_cache, attr), attr
            ).items():
                resolved_idx_keys.setdefault(k, v)
        for k, v in layer_idx_keys.items():
            resolved_idx_keys.setdefault(k, v)

    # past_len: explicit arg, then get_seq_length(), then dict field, then KV sequence dim.
    if past_len is not None:
        resolved_past_len = _require_int_ge(past_len, 0, "past_len")
    else:
        get_seq_len = getattr(hf_cache, "get_seq_length", None)
        if callable(get_seq_len):
            resolved_past_len = _require_int_ge(get_seq_len(), 0, "hf_cache.get_seq_length()")
        elif isinstance(hf_cache, Mapping) and hf_cache.get("past_len") is not None:
            resolved_past_len = _require_int_ge(hf_cache["past_len"], 0, "hf_cache['past_len']")
        elif keys:
            first_k = keys[min(keys)]
            resolved_past_len = int(first_k.shape[-2]) if first_k.ndim >= 2 else 0
        else:
            resolved_past_len = 0

    prefix_ids = (
        None
        if trailing_input_ids is None
        else _slice_trailing_ids(trailing_input_ids, ctx_len, "trailing_input_ids")
    )
    if prefix_ids is None:
        ngram_slots = [v for (_li, si), v in sorted(layer_extra_conv.items()) if si == 2]
        if len(ngram_slots) == 1:
            prefix_ids = ngram_slots[0]

    return BoundarySnapshot(
        recurrent_states=rec,
        conv_states=conv,
        ple_conv_state=resolved_ple_conv,
        key_cache=keys,
        value_cache=vals,
        indexer_key_cache=resolved_idx_keys,
        ple_ngram_prefix_ids=prefix_ids,
        past_len=resolved_past_len,
        indexer_compress_ratio=ratio,
        extra_conv_states=layer_extra_conv,
        extra_recurrent_states=layer_extra_rec,
        indexer_position_ids=layer_idx_pos,
        compression_tails=layer_comp_tails,
    )


class _SnapshotLayerView:
    """Read-only Transformers 5.x layer view backed by an immutable ``SnapshotHybridCache``."""

    def __init__(self, parent: SnapshotHybridCache, layer_idx: int) -> None:
        self._parent = parent
        self.layer_idx = int(layer_idx)
        self.record_past = False
        self.is_sliding = False

    @property
    def is_recording_past(self) -> bool:
        return False

    @property
    def recurrent_states(self) -> dict[int, torch.Tensor | None]:
        out: dict[int, torch.Tensor | None] = {
            0: self._parent.get_recurrent_state(self.layer_idx, 0)
        }
        for li, si in self._parent.snapshot.extra_recurrent_states:
            if li == self.layer_idx:
                out[si] = self._parent.get_recurrent_state(self.layer_idx, si)
        return out

    @property
    def conv_states(self) -> dict[int, torch.Tensor | None]:
        out: dict[int, torch.Tensor | None] = {0: self._parent.get_conv_state(self.layer_idx, 0)}
        for li, si in self._parent.snapshot.extra_conv_states:
            if li == self.layer_idx:
                out[si] = self._parent.get_conv_state(self.layer_idx, si)
        return out

    @property
    def keys(self) -> torch.Tensor | None:
        t = self._parent.snapshot.key_cache.get(self.layer_idx)
        return None if t is None else t.detach().clone()

    @property
    def values(self) -> torch.Tensor | None:
        t = self._parent.snapshot.value_cache.get(self.layer_idx)
        return None if t is None else t.detach().clone()

    @property
    def indexer_keys(self) -> torch.Tensor | None:
        t = self._parent.snapshot.indexer_key_cache.get(self.layer_idx)
        return None if t is None else t.detach().clone()

    @property
    def compressed_states(self) -> dict[str, torch.Tensor]:
        t = self._parent.snapshot.indexer_key_cache.get(self.layer_idx)
        return {} if t is None else {"indexer": t.detach().clone()}

    @property
    def compression_tails(self) -> dict[str, torch.Tensor]:
        t = self._parent.snapshot.compression_tails.get(self.layer_idx)
        return {} if t is None else {"indexer": t.detach().clone()}

    @property
    def indexer_position_ids(self) -> torch.Tensor | None:
        t = self._parent.snapshot.indexer_position_ids.get(self.layer_idx)
        return None if t is None else t.detach().clone()

    @indexer_position_ids.setter
    def indexer_position_ids(self, value: torch.Tensor | None) -> None:
        torch = _torch()
        if value is not None and not torch.is_grad_enabled():
            self._parent._recorded_indexer_position_ids[self.layer_idx] = (
                _require_tensor(value, "indexer_position_ids").detach().clone()
            )

    @property
    def has_previous_state(self) -> dict[int, bool]:
        slots: dict[int, bool] = {
            0: (
                self.layer_idx in self._parent.snapshot.recurrent_states
                or self.layer_idx in self._parent.snapshot.conv_states
            )
        }
        for li, si in self._parent.snapshot.extra_conv_states:
            if li == self.layer_idx:
                slots[si] = True
        for li, si in self._parent.snapshot.extra_recurrent_states:
            if li == self.layer_idx:
                slots[si] = True
        return slots

    def get_seq_length(self) -> int:
        return self._parent.get_seq_length(self.layer_idx)

    def get_mask_sizes(self, cache_position: torch.Tensor) -> tuple[int, int]:
        return self._parent.get_mask_sizes(cache_position, self.layer_idx)

    def get_conv_state(self, state_idx: int = 0) -> torch.Tensor | None:
        return self._parent.get_conv_state(self.layer_idx, state_idx=state_idx)

    def get_recurrent_state(self, state_idx: int = 0) -> torch.Tensor | None:
        return self._parent.get_recurrent_state(self.layer_idx, state_idx=state_idx)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        cache_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._parent.update(key_states, value_states, self.layer_idx, cache_kwargs, **kwargs)

    def update_indexer(self, indexer_key_states: torch.Tensor) -> torch.Tensor:
        return self._parent.update_indexer(indexer_key_states, self.layer_idx)

    def update_conv_state(
        self,
        conv_states: torch.Tensor,
        state_idx: int = 0,
        *,
        conv_kernel_size: int | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        return self._parent.update_conv_state(
            conv_states,
            self.layer_idx,
            state_idx=state_idx,
            conv_kernel_size=conv_kernel_size,
            **kwargs,
        )

    def update_recurrent_state(
        self,
        recurrent_states: torch.Tensor,
        state_idx: int = 0,
        **kwargs: Any,
    ) -> torch.Tensor:
        return self._parent.update_recurrent_state(
            recurrent_states, self.layer_idx, state_idx=state_idx, **kwargs
        )


class _SnapshotLayersSeq:
    """Indexable sequence of ``_SnapshotLayerView`` objects for HF 5.x ``cache.layers``."""

    def __init__(self, parent: SnapshotHybridCache, num_layers: int) -> None:
        self._parent = parent
        self._num_layers = int(num_layers)

    def __len__(self) -> int:
        return self._num_layers

    def __getitem__(self, idx: int) -> _SnapshotLayerView:
        i = int(idx)
        if i < 0:
            i += self._num_layers
        if i < 0:
            raise IndexError(idx)
        return _SnapshotLayerView(self._parent, i)


class SnapshotHybridCache:
    """Non-mutating, checkpoint-recompute-safe cache backed by a ``BoundarySnapshot``.

    Every read returns either a functional concatenation against detached snapshot tensors
    or a fresh detached clone. ``self.snapshot`` is never mutated in place, so calling
    layers repeatedly under ``torch.utils.checkpoint.checkpoint(..., use_reentrant=False)``
    produces identical outputs and gradients to an uncheckpointed forward/backward pass.
    """

    def __init__(
        self,
        snapshot: BoundarySnapshot,
        *,
        chunk_len: int,
        enforce_qsa_alignment: bool = True,
        allow_unaligned_final_chunk: bool = False,
    ) -> None:
        if not isinstance(snapshot, BoundarySnapshot):
            raise ValueError(f"snapshot must be a BoundarySnapshot, got {type(snapshot).__name__}")
        cl = _require_int_ge(chunk_len, 1, "chunk_len")
        ratio = snapshot.indexer_compress_ratio
        if enforce_qsa_alignment and (snapshot.indexer_key_cache or ratio > 1):
            if snapshot.past_len % ratio != 0:
                raise ValueError(
                    f"snapshot.past_len={snapshot.past_len} must be divisible by "
                    f"indexer_compress_ratio={ratio} for QSA boundary alignment"
                )
            if not allow_unaligned_final_chunk and cl % ratio != 0:
                raise ValueError(
                    f"chunk_len={cl} must be divisible by indexer_compress_ratio={ratio} "
                    "for QSA boundary alignment"
                )

        self.snapshot = snapshot
        self.chunk_len = cl
        self.enforce_qsa_alignment = bool(enforce_qsa_alignment)
        self.allow_unaligned_final_chunk = bool(allow_unaligned_final_chunk)
        self._initial_fingerprint = snapshot.fingerprint()

        # Detached staging buffers recorded after forward; never read during forward/recompute.
        self._last_kv_out: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._last_indexer_out: dict[int, torch.Tensor] = {}
        self._recorded_recurrent_states: dict[int, torch.Tensor] = {}
        self._recorded_extra_recurrent_states: dict[tuple[int, int], torch.Tensor] = {}
        self._recorded_conv_states: dict[int, torch.Tensor] = {}
        self._recorded_extra_conv_states: dict[tuple[int, int], torch.Tensor] = {}
        self._recorded_ple_conv_state: torch.Tensor | None = None
        self._recorded_key_cache: dict[int, torch.Tensor] = {}
        self._recorded_value_cache: dict[int, torch.Tensor] = {}
        self._recorded_indexer_key_cache: dict[int, torch.Tensor] = {}
        self._recorded_indexer_position_ids: dict[int, torch.Tensor] = {}
        self._recorded_compression_tails: dict[int, torch.Tensor] = {}
        self._recorded_ple_ngram_prefix_ids: torch.Tensor | None = None
        self._recorded_past_len: int | None = None
        all_layer_ids = (
            set(snapshot.recurrent_states)
            | set(snapshot.conv_states)
            | {li for li, _si in snapshot.extra_conv_states}
            | {li for li, _si in snapshot.extra_recurrent_states}
            | set(snapshot.key_cache)
            | set(snapshot.indexer_key_cache)
            | set(snapshot.indexer_position_ids)
            | set(snapshot.compression_tails)
        )
        n_layers = (max(all_layer_ids) + 1) if all_layer_ids else 0
        self.layers = _SnapshotLayersSeq(self, n_layers)

    def __len__(self) -> int:
        return len(self.layers)

    @property
    def key_cache(self) -> dict[int, torch.Tensor]:
        return {k: v.detach().clone() for k, v in self.snapshot.key_cache.items()}

    @property
    def value_cache(self) -> dict[int, torch.Tensor]:
        return {k: v.detach().clone() for k, v in self.snapshot.value_cache.items()}

    @property
    def conv_states(self) -> dict[int, torch.Tensor]:
        return {k: v.detach().clone() for k, v in self.snapshot.conv_states.items()}

    @property
    def recurrent_states(self) -> dict[int, torch.Tensor]:
        return {k: v.detach().clone() for k, v in self.snapshot.recurrent_states.items()}

    def is_recording_past(self, layer_idx: int | None = None) -> bool:
        """Transformers 5.x LinearAttention compatibility hook (always False for snapshot cache)."""
        if layer_idx is not None:
            _require_int_ge(layer_idx, 0, "layer_idx")
        return False

    def get_recurrent_states_to_keep(self, layer_idx: int | None = None) -> int:
        """Transformers 5.26+ LinearAttention compatibility hook (0 intermediate states kept)."""
        if layer_idx is not None:
            _require_int_ge(layer_idx, 0, "layer_idx")
        return 0

    def increase_count(self, layer_idx: int, count: int = 1, **kwargs: Any) -> None:
        """Transformers 5.26+ LinearAttention compatibility no-op (immutable snapshot)."""
        _ = (count, kwargs)
        _require_int_ge(layer_idx, 0, "layer_idx")

    def has_previous_state(
        self, layer_idx: int | None = None, state_idx: int | None = None
    ) -> bool:
        """Transformers 5.x LinearAttention cache compatibility check."""
        if layer_idx is None:
            return bool(
                self.snapshot.recurrent_states
                or self.snapshot.conv_states
                or self.snapshot.extra_conv_states
                or self.snapshot.extra_recurrent_states
            )
        idx = _require_int_ge(layer_idx, 0, "layer_idx")
        if state_idx is not None:
            si = _require_int_ge(state_idx, 0, "state_idx")
            if si == 0:
                return idx in self.snapshot.recurrent_states or idx in self.snapshot.conv_states
            return (idx, si) in self.snapshot.extra_conv_states or (
                idx,
                si,
            ) in self.snapshot.extra_recurrent_states
        return (
            idx in self.snapshot.recurrent_states
            or idx in self.snapshot.conv_states
            or any(li == idx for li, _ in self.snapshot.extra_conv_states)
            or any(li == idx for li, _ in self.snapshot.extra_recurrent_states)
        )

    def get_query_offset(self, layer_idx: int | None = None) -> int:
        """Transformers 5.x ``create_causal_mask`` helper returning immutable prefix offset."""
        if layer_idx is not None:
            _require_int_ge(layer_idx, 0, "layer_idx")
        return int(self.snapshot.past_len)

    def get_mask_sizes(
        self, cache_position: torch.Tensor | int, layer_idx: int | None = 0
    ) -> tuple[int, int]:
        """Transformers 5.x ``create_causal_mask`` helper returning ``(kv_length, kv_offset)``."""
        if layer_idx is not None:
            _require_int_ge(layer_idx, 0, "layer_idx")
        if isinstance(cache_position, int):
            q_len = int(cache_position)
        elif hasattr(cache_position, "shape"):
            q_len = int(cache_position.shape[0])
        else:
            q_len = self.chunk_len
        return int(self.snapshot.past_len) + q_len, 0

    def update_conv_state(
        self,
        conv_states: torch.Tensor,
        layer_idx: int,
        state_idx: int = 0,
        *,
        conv_kernel_size: int | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Functionally prepend immutable prefix conv tail (matching HF 5.x full state width)."""
        _ = kwargs
        torch = _torch()
        idx = _require_int_ge(layer_idx, 0, "layer_idx")
        si = _require_int_ge(state_idx, 0, "state_idx")
        x_in = _require_tensor(conv_states, "conv_states")
        prev = self.get_conv_state(idx, state_idx=si)
        if prev is None:
            if not torch.is_grad_enabled():
                tail_k = int(conv_kernel_size) if conv_kernel_size is not None else x_in.shape[-1]
                tail = x_in[..., -tail_k:].detach().clone() if tail_k > 0 else x_in.detach().clone()
                if si == 0:
                    self._recorded_conv_states[idx] = tail
                else:
                    self._recorded_extra_conv_states[(idx, si)] = tail
            return x_in
        prefix = prev.detach().to(device=x_in.device, dtype=x_in.dtype)
        if conv_kernel_size is not None:
            keep = max(int(conv_kernel_size), 0)
            if keep == 0:
                return x_in
            if prefix.shape[-1] > keep:
                prefix = prefix[..., -keep:]
        out = torch.cat([prefix, x_in], dim=-1)
        if not torch.is_grad_enabled():
            tail_k = int(conv_kernel_size) if conv_kernel_size is not None else prefix.shape[-1]
            tail = out[..., -tail_k:].detach().clone()
            if si == 0:
                self._recorded_conv_states[idx] = tail
            else:
                self._recorded_extra_conv_states[(idx, si)] = tail
                if si == 1:
                    self._recorded_ple_conv_state = tail
        return out

    def update_recurrent_state(
        self,
        recurrent_states: torch.Tensor,
        layer_idx: int,
        state_idx: int = 0,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Record detached end-of-chunk recurrent state without mutating ``self.snapshot``."""
        _ = kwargs
        torch = _torch()
        idx = _require_int_ge(layer_idx, 0, "layer_idx")
        si = _require_int_ge(state_idx, 0, "state_idx")
        r_in = _require_tensor(recurrent_states, "recurrent_states")
        if not torch.is_grad_enabled():
            rec_f32 = r_in.detach().float().clone()
            if si == 0:
                self._recorded_recurrent_states[idx] = rec_f32
            else:
                self._recorded_extra_recurrent_states[(idx, si)] = rec_f32
        return r_in

    def get_seq_length(self, layer_idx: int = 0) -> int:
        """Return the fixed prefix offset ``snapshot.past_len`` (never drifts on recompute)."""
        _require_int_ge(layer_idx, 0, "layer_idx")
        return int(self.snapshot.past_len)

    def get_usable_length(self, new_seq_length: int, layer_idx: int = 0) -> int:
        """HF cache compatibility helper returning the immutable prefix length."""
        _require_int_ge(new_seq_length, 0, "new_seq_length")
        return self.get_seq_length(layer_idx)

    def get_cache_position(
        self, seq_len: int | None = None, device: torch.device | str | None = None
    ) -> torch.Tensor:
        """Return exact RoPE ``cache_position`` tensor ``[past_len, past_len + L)``."""
        torch = _torch()
        length = self.chunk_len if seq_len is None else _require_int_ge(seq_len, 1, "seq_len")
        return torch.arange(
            self.snapshot.past_len,
            self.snapshot.past_len + length,
            dtype=torch.long,
            device=device,
        )

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Functionally concatenate prefix KV with current chunk KV without mutating snapshot."""
        _ = (cache_kwargs, kwargs)
        torch = _torch()
        idx = _require_int_ge(layer_idx, 0, "layer_idx")
        k_in = _require_tensor(key_states, "key_states")
        v_in = _require_tensor(value_states, "value_states")
        if idx in self.snapshot.key_cache:
            prefix_k = (
                self.snapshot.key_cache[idx].detach().to(device=k_in.device, dtype=k_in.dtype)
            )
            prefix_v = (
                self.snapshot.value_cache[idx].detach().to(device=v_in.device, dtype=v_in.dtype)
            )
            full_k = torch.cat([prefix_k, k_in], dim=-2)
            full_v = torch.cat([prefix_v, v_in], dim=-2)
        else:
            full_k = k_in
            full_v = v_in
        if not torch.is_grad_enabled():
            self._last_kv_out[idx] = (full_k.detach().clone(), full_v.detach().clone())
        return full_k, full_v

    def get_recurrent_state(
        self,
        layer_idx: int,
        state_idx: int = 0,
        device: torch.device | str | None = None,
    ) -> torch.Tensor | None:
        """Return a fresh detached FP32 clone of ``snapshot`` recurrent state for ``(layer_idx, state_idx)``."""
        torch = _torch()
        idx = _require_int_ge(layer_idx, 0, "layer_idx")
        si = _require_int_ge(state_idx, 0, "state_idx")
        if si == 0:
            state = self.snapshot.recurrent_states.get(idx)
        else:
            state = self.snapshot.extra_recurrent_states.get((idx, si))
        if state is None:
            return None
        out = state.detach().to(dtype=torch.float32)
        if device is not None:
            out = out.to(device=device)
        return out.clone()

    def get_conv_state(
        self,
        layer_idx: int,
        state_idx: int = 0,
        device: torch.device | str | None = None,
    ) -> torch.Tensor | None:
        """Return a fresh detached clone of ``snapshot`` conv state for ``(layer_idx, state_idx)``."""
        idx = _require_int_ge(layer_idx, 0, "layer_idx")
        si = _require_int_ge(state_idx, 0, "state_idx")
        if si == 0:
            state = self.snapshot.conv_states.get(idx)
        else:
            state = self.snapshot.extra_conv_states.get((idx, si))
            if state is None and si == 1:
                state = self.snapshot.ple_conv_state
            elif state is None and si == 2:
                state = self.snapshot.ple_ngram_prefix_ids
        if state is None:
            return None
        out = state.detach()
        if device is not None:
            out = out.to(device=device)
        return out.clone()

    def get_ple_conv_state(self, device: torch.device | str | None = None) -> torch.Tensor | None:
        """Return a fresh detached clone of ``snapshot.ple_conv_state``."""
        state = self.snapshot.ple_conv_state
        if state is None:
            return None
        out = state.detach()
        if device is not None:
            out = out.to(device=device)
        return out.clone()

    def update_indexer_keys(self, new_indexer_keys: torch.Tensor, layer_idx: int) -> torch.Tensor:
        """Functionally concatenate QSA prefix indexer keys with ``new_indexer_keys``."""
        torch = _torch()
        idx = _require_int_ge(layer_idx, 0, "layer_idx")
        new_k = _require_tensor(new_indexer_keys, "new_indexer_keys")
        if idx in self.snapshot.indexer_key_cache:
            prefix = (
                self.snapshot.indexer_key_cache[idx]
                .detach()
                .to(device=new_k.device, dtype=new_k.dtype)
            )
            full_k = torch.cat([prefix, new_k], dim=-2)
        else:
            full_k = new_k
        if not torch.is_grad_enabled():
            self._last_indexer_out[idx] = full_k.detach().clone()
        return full_k

    def update_indexer(self, indexer_key_states: torch.Tensor, layer_idx: int) -> torch.Tensor:
        """Transformers 5.x ``DynamicIndexedLayer`` alias for ``update_indexer_keys``."""
        return self.update_indexer_keys(indexer_key_states, layer_idx)

    def get_compression_tail(self, layer_idx: int, name: str = "indexer") -> torch.Tensor | None:
        """Transformers 5.26+ ``DynamicCompressedLayer`` read-only tail accessor."""
        _ = name
        idx = _require_int_ge(layer_idx, 0, "layer_idx")
        tail = self.snapshot.compression_tails.get(idx)
        return None if tail is None else tail.detach().clone()

    def update_compressed_states(
        self,
        states: torch.Tensor,
        layer_idx: int,
        attention_mask: torch.Tensor,
        query_length: int,
        group_size: int = 1,
        name: str = "indexer",
        tail: torch.Tensor | None = None,
        groups: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Non-mutating Transformers 5.26+ ``DynamicCompressedLayer`` compressed-state update."""
        _ = (name, groups)
        torch = _torch()
        idx = _require_int_ge(layer_idx, 0, "layer_idx")
        s_in = _require_tensor(states, "states")
        if tail is not None and not torch.is_grad_enabled():
            self._recorded_compression_tails[idx] = _require_tensor(tail, "tail").detach().clone()

        prev = self.snapshot.indexer_key_cache.get(idx)
        if prev is None:
            out = s_in.contiguous()
        else:
            gs = _require_int_ge(group_size, 1, "group_size")
            ql = _require_int_ge(query_length, 1, "query_length")
            capacity = (int(attention_mask.shape[1]) + gs - 2) // gs
            base = prev.detach().to(device=s_in.device, dtype=s_in.dtype)
            if capacity > int(base.shape[1]):
                base = torch.nn.functional.pad(base, (0, 0, 0, capacity - int(base.shape[1])))
            past_groups = attention_mask[:, -(ql + 1) : -ql].to(device=s_in.device) // gs
            batch_indices = torch.arange(s_in.shape[0], device=s_in.device)[:, None]
            group_indices = past_groups + torch.arange(s_in.shape[1], device=s_in.device)
            out = base.clone()
            out[batch_indices, group_indices] = s_in
        if not torch.is_grad_enabled():
            self._last_indexer_out[idx] = out.detach().clone()
        return out

    def get_ple_ngram_prefix_ids(self, batch_size: int | None = None) -> torch.Tensor | None:
        """Return cloned CPU ``int64`` trailing PLE prefix IDs (broadcasting batch=1 if needed)."""
        torch = _torch()
        ids = self.snapshot.ple_ngram_prefix_ids
        if ids is None:
            return None
        out = ids.detach().to(device="cpu", dtype=torch.int64).clone()
        if batch_size is None:
            return out
        bsz = _require_int_ge(batch_size, 1, "batch_size")
        if out.shape[0] == bsz:
            return out
        if out.shape[0] == 1:
            return out.expand(bsz, -1).contiguous().clone()
        raise ValueError(
            f"ple_ngram_prefix_ids batch size {out.shape[0]} does not match batch_size={bsz}"
        )

    def record_chunk_outputs(
        self,
        *,
        recurrent_states: Mapping[int, torch.Tensor] | None = None,
        conv_states: Mapping[int, torch.Tensor] | None = None,
        ple_conv_state: torch.Tensor | None = None,
        key_cache: Mapping[int, torch.Tensor] | None = None,
        value_cache: Mapping[int, torch.Tensor] | None = None,
        indexer_key_cache: Mapping[int, torch.Tensor] | None = None,
        trailing_input_ids: torch.Tensor | None = None,
        ple_context_len: int | None = None,
        chunk_len: int | None = None,
    ) -> None:
        """Stage detached end-of-chunk states for constructing the next ``BoundarySnapshot``."""
        if recurrent_states is not None:
            self._recorded_recurrent_states.update(
                _normalize_layer_dict(recurrent_states, "recurrent_states", force_fp32_finite=True)
            )
        if conv_states is not None:
            self._recorded_conv_states.update(_normalize_layer_dict(conv_states, "conv_states"))
        if ple_conv_state is not None:
            self._recorded_ple_conv_state = _clone_detached(ple_conv_state, "ple_conv_state")
        if (key_cache is None) != (value_cache is None):
            raise ValueError("key_cache and value_cache must both be provided or both be None")
        if key_cache is not None and value_cache is not None:
            rec_k = _normalize_layer_dict(key_cache, "key_cache")
            rec_v = _normalize_layer_dict(value_cache, "value_cache")
            if set(rec_k.keys()) != set(rec_v.keys()):
                raise ValueError(
                    f"recorded key_cache and value_cache layer sets differ: "
                    f"keys={sorted(rec_k.keys())}, values={sorted(rec_v.keys())}"
                )
            self._recorded_key_cache.update(rec_k)
            self._recorded_value_cache.update(rec_v)
        if indexer_key_cache is not None:
            self._recorded_indexer_key_cache.update(
                _normalize_layer_dict(indexer_key_cache, "indexer_key_cache")
            )
        if trailing_input_ids is not None:
            ctx_len = self._infer_ple_context_len(trailing_input_ids, ple_context_len)
            self._recorded_ple_ngram_prefix_ids = _slice_trailing_ids(
                trailing_input_ids, ctx_len, "trailing_input_ids"
            )
        if chunk_len is not None:
            cl = _require_int_ge(chunk_len, 1, "chunk_len")
            self._recorded_past_len = self.snapshot.past_len + cl

    def _infer_ple_context_len(
        self, trailing_input_ids: torch.Tensor, ple_context_len: int | None
    ) -> int:
        if ple_context_len is not None:
            return _require_int_ge(ple_context_len, 0, "ple_context_len")
        if self.snapshot.ple_ngram_prefix_ids is not None:
            return int(self.snapshot.ple_ngram_prefix_ids.shape[1])
        ids = _normalize_token_ids(trailing_input_ids, "trailing_input_ids")
        return int(ids.shape[1])

    def to_next_snapshot(
        self,
        *,
        next_past_len: int | None = None,
        trailing_input_ids: torch.Tensor | None = None,
        ple_context_len: int | None = None,
    ) -> BoundarySnapshot:
        """Build the next chunk's immutable ``BoundarySnapshot`` after asserting immutability."""
        self.assert_snapshot_unchanged()

        if next_past_len is not None:
            past_len = _require_int_ge(next_past_len, 0, "next_past_len")
        elif self._recorded_past_len is not None:
            past_len = self._recorded_past_len
        else:
            past_len = self.snapshot.past_len + self.chunk_len

        rec = dict(self.snapshot.recurrent_states)
        rec.update(self._recorded_recurrent_states)

        extra_rec = dict(self.snapshot.extra_recurrent_states)
        extra_rec.update(self._recorded_extra_recurrent_states)

        conv = dict(self.snapshot.conv_states)
        conv.update(self._recorded_conv_states)

        extra_conv = dict(self.snapshot.extra_conv_states)
        extra_conv.update(self._recorded_extra_conv_states)

        ple_conv = (
            self._recorded_ple_conv_state
            if self._recorded_ple_conv_state is not None
            else self.snapshot.ple_conv_state
        )

        keys = dict(self.snapshot.key_cache)
        vals = dict(self.snapshot.value_cache)
        for idx, (k_out, v_out) in self._last_kv_out.items():
            keys[idx] = k_out
            vals[idx] = v_out
        keys.update(self._recorded_key_cache)
        vals.update(self._recorded_value_cache)

        idx_keys = dict(self.snapshot.indexer_key_cache)
        idx_keys.update(self._last_indexer_out)
        idx_keys.update(self._recorded_indexer_key_cache)

        idx_pos = dict(self.snapshot.indexer_position_ids)
        idx_pos.update(self._recorded_indexer_position_ids)

        comp_tails = dict(self.snapshot.compression_tails)
        comp_tails.update(self._recorded_compression_tails)

        if trailing_input_ids is not None:
            ctx_len = self._infer_ple_context_len(trailing_input_ids, ple_context_len)
            prefix_ids = _slice_trailing_ids(trailing_input_ids, ctx_len, "trailing_input_ids")
        elif self._recorded_ple_ngram_prefix_ids is not None:
            prefix_ids = self._recorded_ple_ngram_prefix_ids
        else:
            prefix_ids = self.snapshot.ple_ngram_prefix_ids

        return BoundarySnapshot(
            recurrent_states=rec,
            conv_states=conv,
            ple_conv_state=ple_conv,
            key_cache=keys,
            value_cache=vals,
            indexer_key_cache=idx_keys,
            ple_ngram_prefix_ids=prefix_ids,
            past_len=past_len,
            indexer_compress_ratio=self.snapshot.indexer_compress_ratio,
            extra_conv_states=extra_conv,
            extra_recurrent_states=extra_rec,
            indexer_position_ids=idx_pos,
            compression_tails=comp_tails,
        )

    def verify_snapshot_unchanged(self) -> bool:
        """Return ``True`` iff every snapshot tensor and offset is bitwise identical to init."""
        return self.snapshot.fingerprint() == self._initial_fingerprint

    def assert_snapshot_unchanged(self) -> None:
        """Raise ``RuntimeError`` listing changed keys if any snapshot state was mutated."""
        current = self.snapshot.fingerprint()
        if current != self._initial_fingerprint:
            all_keys = sorted(set(self._initial_fingerprint) | set(current))
            changed = [k for k in all_keys if self._initial_fingerprint.get(k) != current.get(k)]
            raise RuntimeError(
                f"BoundarySnapshot was mutated during forward/recompute! Changed keys: {changed}"
            )


@contextlib.contextmanager
def allow_snapshot_cache_with_checkpointing(model: nn.Module):
    """Preserve immutable ``SnapshotHybridCache`` across HF ``GradientCheckpointingLayer``.

    Supports BOTH:
    - Transformers 5.x ``GradientCheckpointingLayer`` (which wraps ``cls.forward`` in
      ``__init_subclass__`` and checks ``_can_checkpoint_with_cache`` before stripping
      ``cache=None``), and
    - Transformers 4.x / custom checkpointed layers defining ``__call__`` on a subclass
      of ``nn.Module`` that strips ``past_key_values`` / ``cache``.

    Mutable caches are still stripped as usual; only ``SnapshotHybridCache`` is preserved,
    and all patched attributes/methods are restored unconditionally in ``finally:``.
    """
    nn = _nn()
    patched_call: list[tuple[type, Any]] = []
    patched_fwd: list[tuple[type, Any]] = []
    seen_call_classes: set[type] = set()
    seen_fwd_classes: set[type] = set()

    for mod in model.modules():
        if not getattr(mod, "gradient_checkpointing", False):
            continue
        if not hasattr(mod, "_gradient_checkpointing_func"):
            continue
        cls = type(mod)

        # Path 1: Transformers 5.x GradientCheckpointingLayer wraps cls.forward and checks
        # `_can_checkpoint_with_cache` (where `type(self).forward is forward_with_checkpointing`).
        if hasattr(cls, "_can_checkpoint_with_cache") and cls not in seen_fwd_classes:
            seen_fwd_classes.add(cls)
            orig_fwd = cls.forward

            @functools.wraps(orig_fwd)
            def _make_fwd_wrapper(orig_fn, target_cls):
                @functools.wraps(orig_fn)
                def _wrapped_fwd(self_mod, *args, **kwargs):
                    cache_obj = kwargs.get("cache")
                    if cache_obj is None:
                        cache_obj = kwargs.get("past_key_values")
                    if (
                        getattr(self_mod, "gradient_checkpointing", False)
                        and self_mod.training
                        and isinstance(cache_obj, SnapshotHybridCache)
                    ):
                        # `forward_with_checkpointing` checks `type(self).forward is orig_fn`,
                        # so temporarily restore `target_cls.forward = orig_fn` and set
                        # `_can_checkpoint_with_cache = True` for the SnapshotHybridCache call.
                        had_inst_attr = "_can_checkpoint_with_cache" in self_mod.__dict__
                        prev_inst_val = self_mod.__dict__.get("_can_checkpoint_with_cache")
                        self_mod._can_checkpoint_with_cache = True
                        target_cls.forward = orig_fn
                        try:
                            return orig_fn(self_mod, *args, **kwargs)
                        finally:
                            target_cls.forward = _wrapped_fwd
                            if had_inst_attr:
                                self_mod._can_checkpoint_with_cache = prev_inst_val
                            else:
                                self_mod.__dict__.pop("_can_checkpoint_with_cache", None)
                    target_cls.forward = orig_fn
                    try:
                        return orig_fn(self_mod, *args, **kwargs)
                    finally:
                        target_cls.forward = _wrapped_fwd

                return _wrapped_fwd

            cls.forward = _make_fwd_wrapper(orig_fwd, cls)
            patched_fwd.append((cls, orig_fwd))
            continue

        # Path 2: Legacy / custom layers overriding __call__ on a subclass of nn.Module.
        target_cls = None
        for base in cls.__mro__:
            if "__call__" in base.__dict__ and base is not nn.Module:
                target_cls = base
                break
        if target_cls is None or target_cls in seen_call_classes:
            continue
        seen_call_classes.add(target_cls)
        orig_call = target_cls.__call__

        def _make_call_wrapper(orig_fn):
            def _wrapped_call(self_mod, *args, **kwargs):
                cache_obj = kwargs.get("cache")
                if cache_obj is None:
                    cache_obj = kwargs.get("past_key_values")
                if (
                    getattr(self_mod, "gradient_checkpointing", False)
                    and self_mod.training
                    and isinstance(cache_obj, SnapshotHybridCache)
                ):
                    ckpt_fn = self_mod._gradient_checkpointing_func
                    return ckpt_fn(functools.partial(nn.Module.__call__, self_mod, **kwargs), *args)
                return orig_fn(self_mod, *args, **kwargs)

            return _wrapped_call

        target_cls.__call__ = _make_call_wrapper(orig_call)
        patched_call.append((target_cls, orig_call))

    try:
        yield
    finally:
        for target_cls, orig_fwd in patched_fwd:
            target_cls.forward = orig_fwd
        for target_cls, orig_call in patched_call:
            target_cls.__call__ = orig_call


def extract_ple_history(
    input_ids: torch.Tensor,
    chunk_start: int,
    context_len: int,
    eos_token_id: int,
) -> torch.Tensor:
    """Return the exact ``[B, context_len]`` CPU ``int64`` PLE n-gram prefix preceding a chunk.

    - ``chunk_start == 0``: filled with ``eos_token_id``.
    - ``chunk_start >= context_len``: exact real tokens ``input_ids[:, start - ctx : start]``
      (never pads with ``eos_token_id`` on continuation chunks).
    - ``0 < chunk_start < context_len``: left-pads only the missing ``ctx - start`` positions
      with ``eos_token_id`` followed by ``input_ids[:, :start]``.
    """
    torch = _torch()
    ids = _normalize_token_ids(input_ids, "input_ids")
    start = _require_int_ge(chunk_start, 0, "chunk_start")
    ctx = _require_int_ge(context_len, 0, "context_len")
    eos_id = _require_int_ge(eos_token_id, 0, "eos_token_id")
    bsz, full_len = int(ids.shape[0]), int(ids.shape[1])
    if start > full_len:
        raise ValueError(f"chunk_start={start} exceeds input_ids length {full_len}")
    if ctx == 0:
        return torch.empty((bsz, 0), dtype=torch.int64, device="cpu")
    if start == 0:
        return torch.full((bsz, ctx), eos_id, dtype=torch.int64, device="cpu")
    if start >= ctx:
        return ids[:, start - ctx : start].contiguous().clone()
    pad = torch.full((bsz, ctx - start), eos_id, dtype=torch.int64, device="cpu")
    real = ids[:, :start].contiguous().clone()
    return torch.cat([pad, real], dim=1)


def _split_range(start: int, end: int, step: int, requires_grad: bool) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    pos = start
    while pos < end:
        nxt = min(pos + step, end)
        chunks.append(
            {
                "start": pos,
                "end": nxt,
                "length": nxt - pos,
                "requires_grad": requires_grad,
                "cache_position_start": pos,
            }
        )
        pos = nxt
    return chunks


def plan_tbptt_chunks(
    seq_len: int,
    *,
    chunk_len: int = 2048,
    prefix_no_grad_len: int = 0,
    max_chunk_len_24gb: int = 4096,
    device_vram_gb: float = 24.0,
    indexer_compress_ratio: int = 4,
) -> list[dict[str, Any]]:
    """Plan seamless TBPTT chunks over ``[0, seq_len)`` respecting 24 GB VRAM and QSA alignment."""
    total = _require_int_ge(seq_len, 1, "seq_len")
    cl = _require_int_ge(chunk_len, 1, "chunk_len")
    prefix = _require_int_ge(prefix_no_grad_len, 0, "prefix_no_grad_len")
    max_cl = _require_int_ge(max_chunk_len_24gb, 1, "max_chunk_len_24gb")
    ratio = _require_int_ge(indexer_compress_ratio, 1, "indexer_compress_ratio")
    if isinstance(device_vram_gb, bool) or not isinstance(device_vram_gb, (int, float)):
        raise ValueError(f"device_vram_gb must be numeric, got {type(device_vram_gb).__name__}")
    if not math.isfinite(float(device_vram_gb)) or float(device_vram_gb) <= 0.0:
        raise ValueError(f"device_vram_gb must be finite and > 0, got {device_vram_gb}")
    if prefix >= total:
        raise ValueError(f"prefix_no_grad_len={prefix} must be strictly less than seq_len={total}")
    if device_vram_gb <= 24.5 and cl > max_cl:
        raise ValueError(
            f"chunk_len={cl} exceeds max_chunk_len_24gb={max_cl} for device_vram_gb={device_vram_gb}"
        )
    if ratio > 1 and total > cl:
        if cl % ratio != 0:
            raise ValueError(
                f"chunk_len={cl} must be divisible by indexer_compress_ratio={ratio} "
                "when splitting across multiple chunks"
            )
        if prefix % ratio != 0:
            raise ValueError(
                f"prefix_no_grad_len={prefix} must be divisible by indexer_compress_ratio={ratio} "
                "when splitting across multiple chunks"
            )

    chunks = _split_range(0, prefix, cl, requires_grad=False)
    chunks.extend(_split_range(prefix, total, cl, requires_grad=True))
    return chunks


def phase_schedule_for_step(
    step: int,
    total_steps: int,
    *,
    phase_a_steps: int = 50,
    phase_a_seq: int = 2048,
    phase_b_chunk: int = 4096,
    phase_b_seq: int = 8192,
    long_prefix_len: int = 12288,
    long_backward_len: int = 4096,
    long_prefix_every: int = 4,
) -> dict[str, Any]:
    """Return Phase A (2K warm-up) or Phase B (8K multi-chunk / 12K->4K long prefix) schedule."""
    s = _require_int_ge(step, 0, "step")
    tot = _require_int_ge(total_steps, 1, "total_steps")
    pa_steps = _require_int_ge(phase_a_steps, 0, "phase_a_steps")
    pa_seq = _require_int_ge(phase_a_seq, 1, "phase_a_seq")
    pb_chunk = _require_int_ge(phase_b_chunk, 1, "phase_b_chunk")
    pb_seq = _require_int_ge(phase_b_seq, 1, "phase_b_seq")
    lp_len = _require_int_ge(long_prefix_len, 0, "long_prefix_len")
    lb_len = _require_int_ge(long_backward_len, 1, "long_backward_len")
    lp_every = _require_int_ge(long_prefix_every, 1, "long_prefix_every")

    if s < pa_steps:
        return {
            "phase": "A",
            "step": s,
            "total_steps": tot,
            "seq_len": pa_seq,
            "chunk_len": pa_seq,
            "prefix_no_grad_len": 0,
            "is_long_prefix": False,
        }

    b_idx = s - pa_steps
    if (b_idx % lp_every) == (lp_every - 1):
        return {
            "phase": "B",
            "step": s,
            "total_steps": tot,
            "seq_len": lp_len + lb_len,
            "chunk_len": lb_len,
            "prefix_no_grad_len": lp_len,
            "is_long_prefix": True,
        }
    return {
        "phase": "B",
        "step": s,
        "total_steps": tot,
        "seq_len": pb_seq,
        "chunk_len": pb_chunk,
        "prefix_no_grad_len": 0,
        "is_long_prefix": False,
    }
