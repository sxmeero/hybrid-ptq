"""De-risked batched MoE autograd engine and sparse-masked hot-expert GPU AdamW.

Provides:
- ``bucket_width_for_count``: dynamic power-of-2 bucket sizing with no 2048 cap.
- ``BucketedReconstructMoEFunction`` / ``bucketed_reconstruct_moe``: exact forward and
  backward for routed MoE (SwiGLU and gateless ``relu2``) using tiled sequential
  projection reconstruction (``tile_size <= 128``) and bucketed ``torch.bmm``.
- ``RoutedMoEEXL3Bank`` and ``LatentMoEWrapper``: high-level modules that keep packed
  FP32 ``svh`` masters synced with per-expert ``EXL3LinearModule``s while preserving
  upstream activation and router-weight gradients even when experts are frozen.
- ``select_hot_expert_mask`` and ``SparseMaskedExpertAdamW``: sparse-masked GPU AdamW
  with anchored L2 regularization and optional hot-expert state allocation.

Expert projections are assumed bias-free (matching Qwen4 and Bolt-74B routed experts).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - minimal CPU wheel install without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

_AutogradFunction = torch.autograd.Function if torch is not None else object
_NNModule = nn.Module if nn is not None else object
_no_grad = torch.no_grad() if torch is not None else (lambda fn: fn)

__all__ = [
    "BucketedReconstructMoEFunction",
    "LatentMoEWrapper",
    "RoutedMoEEXL3Bank",
    "SparseMaskedExpertAdamW",
    "bucket_width_for_count",
    "bucketed_reconstruct_moe",
    "select_hot_expert_mask",
]

_SUPPORTED_ACTIVATIONS = ("swiglu", "relu2")
_SUPPORTED_ROLES = ("gate", "up", "down")


def bucket_width_for_count(count: int, min_bucket: int = 8) -> int:
    """Return dynamic power-of-2 bucket width for an expert token count (no 2048 cap).

    Examples with ``min_bucket=8``:
    ``0 -> 0``, ``1..8 -> 8``, ``9..16 -> 16``, ``1025..2048 -> 2048``,
    ``2049..4096 -> 4096``, ``4097..8192 -> 8192``.
    """
    c = int(count)
    mb = int(min_bucket)
    if c < 0:
        raise ValueError(f"count must be >= 0, got {count!r}")
    if mb < 1:
        raise ValueError(f"min_bucket must be >= 1, got {min_bucket!r}")
    if c == 0:
        return 0
    return 1 << max(c - 1, mb - 1).bit_length()


def _get_raw_unit_weight(mod: nn.Module) -> torch.Tensor:
    if isinstance(mod, nn.Linear):
        return mod.weight.detach().t()
    if hasattr(mod, "unit_layer"):
        unit = mod.unit_layer
        if hasattr(unit, "reconstruct_unit_weight"):
            return unit.reconstruct_unit_weight().detach()
        if hasattr(unit, "reconstruct_weight"):
            return unit.reconstruct_weight().detach()
        raise ValueError(
            f"unit_layer of type {type(unit).__name__} exposes neither "
            "reconstruct_unit_weight() nor reconstruct_weight()"
        )
    if hasattr(mod, "reconstruct_unit_weight"):
        return mod.reconstruct_unit_weight().detach()
    if hasattr(mod, "reconstruct_weight"):
        return mod.reconstruct_weight().detach()
    raise TypeError(
        f"Unsupported expert projection module type {type(mod).__name__}; expected "
        "EXL3LinearModule, EXL3UnitLayer, DenseUnitLayer, nn.Linear, or a module "
        "exposing reconstruct_unit_weight()/reconstruct_weight()"
    )


def _reconstruct_expert_unit_weight(
    mod: nn.Module,
    out_buf: torch.Tensor | None = None,
    *,
    apply_suh: bool = True,
) -> torch.Tensor:
    """Reconstruct ``[in_features, out_features]`` unit weight for an expert projection.

    Copies directly into ``out_buf`` when provided to avoid ``torch.stack()`` double copies.
    Never mutates the source module weight in place.
    """
    w = _get_raw_unit_weight(mod)
    if w.dim() != 2:
        raise ValueError(
            f"reconstructed expert weight for {type(mod).__name__} must be 2-D, "
            f"got shape {tuple(w.shape)}"
        )
    sm = getattr(mod, "suh_mult", None) if apply_suh else None
    if sm is not None:
        sm_d = sm.detach()
        if sm_d.dim() != 1 or sm_d.shape[0] != w.shape[0]:
            raise ValueError(
                f"suh_mult shape {tuple(sm_d.shape)} incompatible with weight shape {tuple(w.shape)}"
            )
    if out_buf is not None:
        if tuple(out_buf.shape) != tuple(w.shape):
            raise ValueError(
                f"out_buf shape {tuple(out_buf.shape)} != reconstructed weight shape {tuple(w.shape)}"
            )
        out_buf.copy_(w)
        if sm is not None:
            out_buf.mul_(sm.detach().to(device=out_buf.device, dtype=out_buf.dtype).unsqueeze(-1))
        return out_buf
    if sm is not None:
        return w * sm.detach().to(device=w.device, dtype=w.dtype).unsqueeze(-1)
    return w


def _fill_tile_weights(
    layers: Sequence[nn.Module],
    entries: list[tuple[int, int, int]],
    slab: torch.Tensor,
    in_dim: int,
    out_dim: int,
    *,
    apply_suh: bool,
) -> torch.Tensor:
    m = len(entries)
    tile_w = slab[: m * in_dim * out_dim].view(m, in_dim, out_dim)
    for i, (expert_idx, _start, _cnt) in enumerate(entries):
        _reconstruct_expert_unit_weight(layers[expert_idx], out_buf=tile_w[i], apply_suh=apply_suh)
    return tile_w


def _group_experts_by_bucket(
    counts: list[int], min_bucket: int
) -> dict[int, list[tuple[int, int, int]]]:
    buckets: dict[int, list[tuple[int, int, int]]] = {}
    cursor = 0
    for e, c in enumerate(counts):
        c_int = int(c)
        if c_int > 0:
            b_width = bucket_width_for_count(c_int, min_bucket)
            buckets.setdefault(b_width, []).append((e, cursor, c_int))
        cursor += c_int
    return buckets


def _build_tile_index_pack(
    entries: list[tuple[int, int, int]],
    b_width: int,
    order: torch.Tensor,
    top_k: int,
    acc_dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    flat_len = int(order.numel())
    expert_ids_t = torch.tensor([e for e, _s, _c in entries], dtype=torch.long, device=device)
    starts_t = torch.tensor([s for _e, s, _c in entries], dtype=torch.long, device=device)
    counts_tile_t = torch.tensor([c for _e, _s, c in entries], dtype=torch.long, device=device)
    col_arange = torch.arange(b_width, dtype=torch.long, device=device).unsqueeze(0)
    valid_mask_bool = col_arange < counts_tile_t.unsqueeze(1)
    flat_order_idx = (starts_t.unsqueeze(1) + col_arange).clamp_max(flat_len - 1)
    flat_order_idx = torch.where(valid_mask_bool, flat_order_idx, torch.zeros_like(flat_order_idx))
    sel_tile = order[flat_order_idx]
    tok_tile = torch.div(sel_tile, top_k, rounding_mode="floor")
    valid_mask = valid_mask_bool.to(acc_dtype)
    return expert_ids_t, tok_tile, sel_tile, valid_mask_bool, valid_mask


def _validate_moe_inputs(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    svh_gate: torch.Tensor | None,
    svh_up: torch.Tensor,
    svh_down: torch.Tensor,
    gate_layers: Sequence[nn.Module] | None,
    up_layers: Sequence[nn.Module],
    down_layers: Sequence[nn.Module],
    activation: str,
    tile_size: int,
    min_bucket: int,
    suh_gate: torch.Tensor | None,
    suh_up: torch.Tensor | None,
    suh_down: torch.Tensor | None,
    hits_out: torch.Tensor | None,
) -> tuple[int, int, int, int, int]:
    if activation not in _SUPPORTED_ACTIVATIONS:
        raise ValueError(
            f"unsupported activation {activation!r}; expected one of {_SUPPORTED_ACTIVATIONS}"
        )
    if hidden_states.dim() != 2:
        raise ValueError(
            f"hidden_states must be 2-D [T, H], got shape {tuple(hidden_states.shape)}"
        )
    if top_k_index.dim() != 2 or top_k_index.shape[0] != hidden_states.shape[0]:
        raise ValueError(
            f"top_k_index must be 2-D [T, top_k] matching hidden_states T={hidden_states.shape[0]}, "
            f"got shape {tuple(top_k_index.shape)}"
        )
    if top_k_index.is_floating_point() or top_k_index.dtype == torch.bool:
        raise ValueError(f"top_k_index must be an integer tensor, got dtype {top_k_index.dtype}")
    if tuple(top_k_weights.shape) != tuple(top_k_index.shape):
        raise ValueError(
            f"top_k_weights shape {tuple(top_k_weights.shape)} != "
            f"top_k_index shape {tuple(top_k_index.shape)}"
        )
    if int(tile_size) < 1:
        raise ValueError(f"tile_size must be >= 1, got {tile_size!r}")
    if int(min_bucket) < 1:
        raise ValueError(f"min_bucket must be >= 1, got {min_bucket!r}")

    num_tokens, hidden_dim = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    top_k = int(top_k_index.shape[1])
    num_experts = len(up_layers)
    if num_experts < 1:
        raise ValueError("up_layers must contain at least 1 expert")
    if len(down_layers) != num_experts:
        raise ValueError(f"len(down_layers)={len(down_layers)} != len(up_layers)={num_experts}")
    if svh_up.dim() != 2 or svh_up.shape[0] != num_experts:
        raise ValueError(f"svh_up must have shape [{num_experts}, I], got {tuple(svh_up.shape)}")
    inter_dim = int(svh_up.shape[1])
    if inter_dim < 1:
        raise ValueError(f"intermediate_size must be >= 1, got {inter_dim}")
    if tuple(svh_down.shape) != (num_experts, hidden_dim):
        raise ValueError(f"svh_down shape {tuple(svh_down.shape)} != {(num_experts, hidden_dim)}")

    if activation == "swiglu":
        if gate_layers is None or len(gate_layers) != num_experts:
            raise ValueError(f"activation='swiglu' requires gate_layers with length {num_experts}")
        if svh_gate is None or tuple(svh_gate.shape) != (num_experts, inter_dim):
            got = None if svh_gate is None else tuple(svh_gate.shape)
            raise ValueError(
                f"activation='swiglu' requires svh_gate of shape {(num_experts, inter_dim)}, "
                f"got {got}"
            )
    else:
        if gate_layers is not None or svh_gate is not None:
            raise ValueError(
                "activation='relu2' is gateless: gate_layers and svh_gate must be None"
            )
        if suh_gate is not None:
            raise ValueError("activation='relu2' is gateless: suh_gate must be None")

    if suh_gate is not None and tuple(suh_gate.shape) != (num_experts, hidden_dim):
        raise ValueError(f"suh_gate shape {tuple(suh_gate.shape)} != {(num_experts, hidden_dim)}")
    if suh_up is not None and tuple(suh_up.shape) != (num_experts, hidden_dim):
        raise ValueError(f"suh_up shape {tuple(suh_up.shape)} != {(num_experts, hidden_dim)}")
    if suh_down is not None and tuple(suh_down.shape) != (num_experts, inter_dim):
        raise ValueError(f"suh_down shape {tuple(suh_down.shape)} != {(num_experts, inter_dim)}")
    if hits_out is not None and tuple(hits_out.shape) != (num_experts,):
        raise ValueError(f"hits_out shape {tuple(hits_out.shape)} != {(num_experts,)}")

    return num_tokens, hidden_dim, inter_dim, top_k, num_experts


def _acc_dtype_for(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype == torch.float64 else torch.float32


class BucketedReconstructMoEFunction(_AutogradFunction):
    """Exact tiled-reconstruction, power-of-2 bucketed ``torch.bmm`` MoE autograd function.

    Saves only unpadded packed tensors across forward->backward and reconstructs per-tile
    weights sequentially inside a single reusable ``[m, H, I]`` slab.
    """

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        svh_gate_or_none: torch.Tensor | None,
        svh_up: torch.Tensor,
        svh_down: torch.Tensor,
        gate_layers: Sequence[nn.Module] | None,
        up_layers: Sequence[nn.Module],
        down_layers: Sequence[nn.Module],
        activation: str = "swiglu",
        tile_size: int = 128,
        min_bucket: int = 8,
        suh_gate_or_none: torch.Tensor | None = None,
        suh_up_or_none: torch.Tensor | None = None,
        suh_down_or_none: torch.Tensor | None = None,
        hits_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tile_size_i = int(tile_size)
        min_bucket_i = int(min_bucket)
        num_tokens, hidden_dim, inter_dim, top_k, num_experts = _validate_moe_inputs(
            hidden_states,
            top_k_index,
            top_k_weights,
            svh_gate_or_none,
            svh_up,
            svh_down,
            gate_layers,
            up_layers,
            down_layers,
            activation,
            tile_size_i,
            min_bucket_i,
            suh_gate_or_none,
            suh_up_or_none,
            suh_down_or_none,
            hits_out,
        )

        device = hidden_states.device
        bmm_dtype = hidden_states.dtype
        acc_dtype = _acc_dtype_for(bmm_dtype)
        flat_e = top_k_index.reshape(-1)
        if flat_e.dtype != torch.long:
            flat_e = flat_e.to(torch.long)
        flat_w = top_k_weights.reshape(-1)

        if flat_e.numel() == 0:
            counts_t = torch.zeros(num_experts, dtype=torch.int64, device=device)
            if hits_out is not None:
                with torch.no_grad():
                    hits_out.copy_(counts_t.to(device=hits_out.device, dtype=hits_out.dtype))
            order = torch.empty(0, dtype=torch.long, device=device)
            counts = [0] * num_experts
            output = hidden_states.new_zeros((num_tokens, hidden_dim))
        else:
            order = torch.argsort(flat_e, stable=True)
            counts_t = torch.bincount(flat_e, minlength=num_experts)
            if hits_out is not None:
                with torch.no_grad():
                    hits_out.copy_(counts_t.to(device=hits_out.device, dtype=hits_out.dtype))
            # Single CPU sync per MoE layer.
            counts = counts_t.tolist()
            if len(counts) != num_experts:
                raise ValueError(
                    f"top_k_index contains expert id >= num_experts ({num_experts}); "
                    f"bincount length={len(counts)}"
                )

            buckets = _group_experts_by_bucket(counts, min_bucket_i)
            max_tile_m = max(
                (min(tile_size_i, len(entries)) for entries in buckets.values()), default=0
            )
            w_slab = torch.empty(
                max_tile_m * hidden_dim * inter_dim, dtype=bmm_dtype, device=device
            )
            output_acc = torch.zeros((num_tokens, hidden_dim), dtype=acc_dtype, device=device)
            h_det = hidden_states.detach()
            svh_g_det = svh_gate_or_none.detach() if svh_gate_or_none is not None else None
            svh_u_det = svh_up.detach()
            svh_d_det = svh_down.detach()
            suh_g_det = suh_gate_or_none.detach() if suh_gate_or_none is not None else None
            suh_u_det = suh_up_or_none.detach() if suh_up_or_none is not None else None
            suh_d_det = suh_down_or_none.detach() if suh_down_or_none is not None else None
            apply_suh_g = suh_g_det is None
            apply_suh_u = suh_u_det is None
            apply_suh_d = suh_d_det is None

            for b_width in sorted(buckets):
                bucket_entries = buckets[b_width]
                for offset in range(0, len(bucket_entries), tile_size_i):
                    entries = bucket_entries[offset : offset + tile_size_i]
                    expert_ids_t, tok_tile, sel_tile, valid_mask_bool, valid_mask = (
                        _build_tile_index_pack(entries, b_width, order, top_k, acc_dtype, device)
                    )
                    mask_3d = valid_mask.unsqueeze(-1)
                    x_pad = h_det[tok_tile].to(acc_dtype) * mask_3d

                    if activation == "swiglu":
                        w_tile = _fill_tile_weights(
                            gate_layers,  # type: ignore[arg-type]
                            entries,
                            w_slab,
                            hidden_dim,
                            inter_dim,
                            apply_suh=apply_suh_g,
                        )
                        x_g = (
                            x_pad * suh_g_det[expert_ids_t].unsqueeze(1).to(acc_dtype)
                            if suh_g_det is not None
                            else x_pad
                        )
                        g_unit = torch.bmm(x_g.to(bmm_dtype), w_tile).to(acc_dtype) * mask_3d
                        g = g_unit * svh_g_det[expert_ids_t].unsqueeze(1).to(acc_dtype)  # type: ignore[index]

                    w_tile = _fill_tile_weights(
                        up_layers,
                        entries,
                        w_slab,
                        hidden_dim,
                        inter_dim,
                        apply_suh=apply_suh_u,
                    )
                    x_u = (
                        x_pad * suh_u_det[expert_ids_t].unsqueeze(1).to(acc_dtype)
                        if suh_u_det is not None
                        else x_pad
                    )
                    u_unit = torch.bmm(x_u.to(bmm_dtype), w_tile).to(acc_dtype) * mask_3d
                    u = u_unit * svh_u_det[expert_ids_t].unsqueeze(1).to(acc_dtype)

                    if activation == "swiglu":
                        act = F.silu(g) * u * mask_3d
                    else:
                        r = F.relu(u)
                        act = (r * r) * mask_3d

                    w_tile = _fill_tile_weights(
                        down_layers,
                        entries,
                        w_slab,
                        inter_dim,
                        hidden_dim,
                        apply_suh=apply_suh_d,
                    )
                    act_d = (
                        act * suh_d_det[expert_ids_t].unsqueeze(1).to(acc_dtype)
                        if suh_d_det is not None
                        else act
                    )
                    y_unit = torch.bmm(act_d.to(bmm_dtype), w_tile).to(acc_dtype) * mask_3d
                    y = (y_unit * svh_d_det[expert_ids_t].unsqueeze(1).to(acc_dtype)) * mask_3d

                    flat_valid = valid_mask_bool.reshape(-1)
                    tok_valid = tok_tile.reshape(-1)[flat_valid]
                    sel_valid = sel_tile.reshape(-1)[flat_valid]
                    y_valid = y.reshape(-1, hidden_dim)[flat_valid]
                    w_valid = flat_w.detach()[sel_valid].to(acc_dtype).unsqueeze(-1)
                    output_acc.index_add_(0, tok_valid, y_valid * w_valid)

            output = output_acc.to(bmm_dtype)

        ctx.save_for_backward(
            hidden_states,
            top_k_index,
            top_k_weights,
            order,
            svh_gate_or_none,
            svh_up,
            svh_down,
            suh_gate_or_none,
            suh_up_or_none,
            suh_down_or_none,
        )
        ctx.gate_layers = gate_layers
        ctx.up_layers = up_layers
        ctx.down_layers = down_layers
        ctx.counts = counts
        ctx.activation = activation
        ctx.tile_size = tile_size_i
        ctx.min_bucket = min_bucket_i
        ctx.num_experts = num_experts
        ctx.hidden_dim = hidden_dim
        ctx.inter_dim = inter_dim
        ctx.top_k = top_k
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (
            hidden_states,
            top_k_index,
            top_k_weights,
            order,
            svh_gate,
            svh_up,
            svh_down,
            suh_gate,
            suh_up,
            suh_down,
        ) = ctx.saved_tensors
        gate_layers = ctx.gate_layers
        up_layers = ctx.up_layers
        down_layers = ctx.down_layers
        counts: list[int] = ctx.counts
        activation: str = ctx.activation
        tile_size: int = ctx.tile_size
        min_bucket: int = ctx.min_bucket
        hidden_dim: int = ctx.hidden_dim
        inter_dim: int = ctx.inter_dim
        top_k: int = ctx.top_k

        needs = ctx.needs_input_grad
        need_x = bool(needs[0])
        need_w = bool(needs[2])
        need_svh_gate = bool(needs[3]) and svh_gate is not None
        need_svh_up = bool(needs[4])
        need_svh_down = bool(needs[5])
        need_suh_gate = bool(needs[12]) and suh_gate is not None
        need_suh_up = bool(needs[13]) and suh_up is not None
        need_suh_down = bool(needs[14]) and suh_down is not None

        device = hidden_states.device
        bmm_dtype = hidden_states.dtype
        acc_dtype = _acc_dtype_for(bmm_dtype)
        num_tokens = int(hidden_states.shape[0])

        grad_x_acc = (
            torch.zeros((num_tokens, hidden_dim), dtype=acc_dtype, device=device)
            if need_x
            else None
        )
        grad_flat_w_acc = (
            torch.zeros((num_tokens * top_k,), dtype=acc_dtype, device=device) if need_w else None
        )
        grad_svh_gate_acc = (
            torch.zeros_like(svh_gate, dtype=acc_dtype)
            if need_svh_gate and svh_gate is not None
            else None
        )
        grad_svh_up_acc = torch.zeros_like(svh_up, dtype=acc_dtype) if need_svh_up else None
        grad_svh_down_acc = torch.zeros_like(svh_down, dtype=acc_dtype) if need_svh_down else None
        grad_suh_gate_acc = (
            torch.zeros_like(suh_gate, dtype=acc_dtype)
            if need_suh_gate and suh_gate is not None
            else None
        )
        grad_suh_up_acc = (
            torch.zeros_like(suh_up, dtype=acc_dtype)
            if need_suh_up and suh_up is not None
            else None
        )
        grad_suh_down_acc = (
            torch.zeros_like(suh_down, dtype=acc_dtype)
            if need_suh_down and suh_down is not None
            else None
        )

        any_grad = any(
            (
                need_x,
                need_w,
                need_svh_gate,
                need_svh_up,
                need_svh_down,
                need_suh_gate,
                need_suh_up,
                need_suh_down,
            )
        )
        if any_grad and order.numel() > 0:
            buckets = _group_experts_by_bucket(counts, min_bucket)
            max_tile_m = max(
                (min(tile_size, len(entries)) for entries in buckets.values()), default=0
            )
            w_slab = torch.empty(
                max_tile_m * hidden_dim * inter_dim, dtype=bmm_dtype, device=device
            )
            flat_w = top_k_weights.detach().reshape(-1)
            h_det = hidden_states.detach()
            go_det = grad_output.detach()
            svh_g_det = svh_gate.detach() if svh_gate is not None else None
            svh_u_det = svh_up.detach()
            svh_d_det = svh_down.detach()
            suh_g_det = suh_gate.detach() if suh_gate is not None else None
            suh_u_det = suh_up.detach() if suh_up is not None else None
            suh_d_det = suh_down.detach() if suh_down is not None else None
            apply_suh_g = suh_g_det is None
            apply_suh_u = suh_u_det is None
            apply_suh_d = suh_d_det is None

            for b_width in sorted(buckets):
                bucket_entries = buckets[b_width]
                for offset in range(0, len(bucket_entries), tile_size):
                    entries = bucket_entries[offset : offset + tile_size]
                    expert_ids_t, tok_tile, sel_tile, valid_mask_bool, valid_mask = (
                        _build_tile_index_pack(entries, b_width, order, top_k, acc_dtype, device)
                    )
                    mask_3d = valid_mask.unsqueeze(-1)
                    x_pad = h_det[tok_tile].to(acc_dtype) * mask_3d
                    grad_out_pad = go_det[tok_tile].to(acc_dtype) * mask_3d
                    w_pad = flat_w[sel_tile].to(acc_dtype) * valid_mask
                    grad_y_pad = (grad_out_pad * w_pad.unsqueeze(-1)) * mask_3d

                    svh_u_e = svh_u_det[expert_ids_t].unsqueeze(1).to(acc_dtype)
                    svh_d_e = svh_d_det[expert_ids_t].unsqueeze(1).to(acc_dtype)
                    svh_g_e = (
                        svh_g_det[expert_ids_t].unsqueeze(1).to(acc_dtype)
                        if svh_g_det is not None
                        else None
                    )
                    suh_g_e = (
                        suh_g_det[expert_ids_t].unsqueeze(1).to(acc_dtype)
                        if suh_g_det is not None
                        else None
                    )
                    suh_u_e = (
                        suh_u_det[expert_ids_t].unsqueeze(1).to(acc_dtype)
                        if suh_u_det is not None
                        else None
                    )
                    suh_d_e = (
                        suh_d_det[expert_ids_t].unsqueeze(1).to(acc_dtype)
                        if suh_d_det is not None
                        else None
                    )

                    if activation == "swiglu":
                        w_tile = _fill_tile_weights(
                            gate_layers,
                            entries,
                            w_slab,
                            hidden_dim,
                            inter_dim,
                            apply_suh=apply_suh_g,
                        )
                        x_g = x_pad * suh_g_e if suh_g_e is not None else x_pad
                        g_unit = torch.bmm(x_g.to(bmm_dtype), w_tile).to(acc_dtype) * mask_3d
                        g = g_unit * svh_g_e

                    w_tile = _fill_tile_weights(
                        up_layers,
                        entries,
                        w_slab,
                        hidden_dim,
                        inter_dim,
                        apply_suh=apply_suh_u,
                    )
                    x_u = x_pad * suh_u_e if suh_u_e is not None else x_pad
                    u_unit = torch.bmm(x_u.to(bmm_dtype), w_tile).to(acc_dtype) * mask_3d
                    u = u_unit * svh_u_e

                    if activation == "swiglu":
                        sig_g = torch.sigmoid(g)
                        silu_g = g * sig_g
                        act = (silu_g * u) * mask_3d
                    else:
                        relu_u = F.relu(u)
                        act = (relu_u * relu_u) * mask_3d

                    act_d = act * suh_d_e if suh_d_e is not None else act
                    w_tile_down = _fill_tile_weights(
                        down_layers,
                        entries,
                        w_slab,
                        inter_dim,
                        hidden_dim,
                        apply_suh=apply_suh_d,
                    )

                    if need_w or need_svh_down:
                        y_unit = torch.bmm(act_d.to(bmm_dtype), w_tile_down).to(acc_dtype) * mask_3d
                        if need_w and grad_flat_w_acc is not None:
                            y_down = y_unit * svh_d_e
                            gw_pad = (grad_out_pad * y_down).sum(dim=-1) * valid_mask
                            flat_valid = valid_mask_bool.reshape(-1)
                            grad_flat_w_acc.index_add_(
                                0,
                                sel_tile.reshape(-1)[flat_valid],
                                gw_pad.reshape(-1)[flat_valid],
                            )
                        if need_svh_down and grad_svh_down_acc is not None:
                            grad_svh_down_acc.index_add_(
                                0, expert_ids_t, (grad_y_pad * y_unit).sum(dim=1)
                            )

                    # Zero padded rows strictly before backpropagating into activations/weights.
                    grad_y_pad = grad_y_pad * mask_3d
                    grad_y_unit = grad_y_pad * svh_d_e
                    grad_act_d = (
                        torch.bmm(grad_y_unit.to(bmm_dtype), w_tile_down.transpose(1, 2)).to(
                            acc_dtype
                        )
                        * mask_3d
                    )
                    if need_suh_down and grad_suh_down_acc is not None:
                        grad_suh_down_acc.index_add_(0, expert_ids_t, (grad_act_d * act).sum(dim=1))
                    grad_act = (
                        grad_act_d * suh_d_e if suh_d_e is not None else grad_act_d
                    ) * mask_3d

                    if activation == "swiglu":
                        dsilu_dg = sig_g * (1.0 + g * (1.0 - sig_g))
                        grad_g = (grad_act * u * dsilu_dg) * mask_3d
                        grad_u = (grad_act * silu_g) * mask_3d
                    else:
                        grad_u = (grad_act * (2.0 * relu_u)) * mask_3d

                    if need_svh_up and grad_svh_up_acc is not None:
                        grad_svh_up_acc.index_add_(0, expert_ids_t, (grad_u * u_unit).sum(dim=1))

                    grad_x_pad: torch.Tensor | None = None
                    if need_x or need_suh_up:
                        w_tile_up = _fill_tile_weights(
                            up_layers,
                            entries,
                            w_slab,
                            hidden_dim,
                            inter_dim,
                            apply_suh=apply_suh_u,
                        )
                        grad_u_unit = (grad_u * svh_u_e) * mask_3d
                        grad_x_u = (
                            torch.bmm(grad_u_unit.to(bmm_dtype), w_tile_up.transpose(1, 2)).to(
                                acc_dtype
                            )
                            * mask_3d
                        )
                        if need_suh_up and grad_suh_up_acc is not None:
                            grad_suh_up_acc.index_add_(
                                0, expert_ids_t, (grad_x_u * x_pad).sum(dim=1)
                            )
                        if need_x:
                            grad_x_pad = grad_x_u * suh_u_e if suh_u_e is not None else grad_x_u

                    if activation == "swiglu":
                        if need_svh_gate and grad_svh_gate_acc is not None:
                            grad_svh_gate_acc.index_add_(
                                0, expert_ids_t, (grad_g * g_unit).sum(dim=1)
                            )
                        if need_x or need_suh_gate:
                            w_tile_gate = _fill_tile_weights(
                                gate_layers,
                                entries,
                                w_slab,
                                hidden_dim,
                                inter_dim,
                                apply_suh=apply_suh_g,
                            )
                            grad_g_unit = (grad_g * svh_g_e) * mask_3d
                            grad_x_g = (
                                torch.bmm(
                                    grad_g_unit.to(bmm_dtype), w_tile_gate.transpose(1, 2)
                                ).to(acc_dtype)
                                * mask_3d
                            )
                            if need_suh_gate and grad_suh_gate_acc is not None:
                                grad_suh_gate_acc.index_add_(
                                    0, expert_ids_t, (grad_x_g * x_pad).sum(dim=1)
                                )
                            if need_x:
                                grad_x_g_in = (
                                    grad_x_g * suh_g_e if suh_g_e is not None else grad_x_g
                                )
                                grad_x_pad = (
                                    grad_x_g_in if grad_x_pad is None else grad_x_pad + grad_x_g_in
                                )

                    if need_x and grad_x_acc is not None and grad_x_pad is not None:
                        flat_valid = valid_mask_bool.reshape(-1)
                        tok_valid = tok_tile.reshape(-1)[flat_valid]
                        grad_x_acc.index_add_(
                            0, tok_valid, grad_x_pad.reshape(-1, hidden_dim)[flat_valid]
                        )

        grad_x = grad_x_acc.to(hidden_states.dtype) if grad_x_acc is not None else None
        grad_w = (
            grad_flat_w_acc.reshape(top_k_index.shape).to(top_k_weights.dtype)
            if grad_flat_w_acc is not None
            else None
        )
        grad_svh_gate = (
            grad_svh_gate_acc.to(svh_gate.dtype)
            if grad_svh_gate_acc is not None and svh_gate is not None
            else None
        )
        grad_svh_up = grad_svh_up_acc.to(svh_up.dtype) if grad_svh_up_acc is not None else None
        grad_svh_down = (
            grad_svh_down_acc.to(svh_down.dtype) if grad_svh_down_acc is not None else None
        )
        grad_suh_gate = (
            grad_suh_gate_acc.to(suh_gate.dtype)
            if grad_suh_gate_acc is not None and suh_gate is not None
            else None
        )
        grad_suh_up = (
            grad_suh_up_acc.to(suh_up.dtype)
            if grad_suh_up_acc is not None and suh_up is not None
            else None
        )
        grad_suh_down = (
            grad_suh_down_acc.to(suh_down.dtype)
            if grad_suh_down_acc is not None and suh_down is not None
            else None
        )
        return (
            grad_x,
            None,
            grad_w,
            grad_svh_gate,
            grad_svh_up,
            grad_svh_down,
            None,
            None,
            None,
            None,
            None,
            None,
            grad_suh_gate,
            grad_suh_up,
            grad_suh_down,
            None,
        )


def bucketed_reconstruct_moe(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    *,
    svh_up: torch.Tensor,
    svh_down: torch.Tensor,
    up_layers: Sequence[nn.Module],
    down_layers: Sequence[nn.Module],
    svh_gate: torch.Tensor | None = None,
    gate_layers: Sequence[nn.Module] | None = None,
    activation: str = "swiglu",
    tile_size: int = 128,
    min_bucket: int = 8,
    suh_gate: torch.Tensor | None = None,
    suh_up: torch.Tensor | None = None,
    suh_down: torch.Tensor | None = None,
    hits_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Ergonomic keyword wrapper around :class:`BucketedReconstructMoEFunction`."""
    return BucketedReconstructMoEFunction.apply(
        hidden_states,
        top_k_index,
        top_k_weights,
        svh_gate,
        svh_up,
        svh_down,
        gate_layers,
        up_layers,
        down_layers,
        activation,
        tile_size,
        min_bucket,
        suh_gate,
        suh_up,
        suh_down,
        hits_out,
    )


def _extract_svh_bank(mods: nn.ModuleList, expected_dim: int) -> torch.Tensor:
    rows: list[torch.Tensor] = []
    for mod in mods:
        svh = getattr(mod, "svh", None)
        if isinstance(svh, torch.Tensor):
            t = svh.detach().float().clone()
            if tuple(t.shape) != (expected_dim,):
                raise ValueError(f"expert svh shape {tuple(t.shape)} != expected {(expected_dim,)}")
            rows.append(t)
        else:
            ref_param = next(mod.parameters(), None)
            dev = ref_param.device if ref_param is not None else torch.device("cpu")
            rows.append(torch.ones(expected_dim, dtype=torch.float32, device=dev))
    return torch.stack(rows, dim=0)


class RoutedMoEEXL3Bank(_NNModule):
    """High-level routed MoE bank backed by per-expert EXL3 or Linear modules.

    Manages packed ``[E, out_dim]`` FP32 master ``svh_*`` parameters synced with
    per-expert ``EXL3LinearModule.svh``.  When ``freeze=True``, ``svh_*`` and expert
    module parameters are frozen without wrapping ``forward`` in ``torch.no_grad()``,
    so gradients still flow cleanly to ``hidden_states`` and ``top_k_weights``.
    """

    def __init__(
        self,
        ups: nn.ModuleList,
        downs: nn.ModuleList,
        *,
        gates: nn.ModuleList | None = None,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        activation: str = "swiglu",
        freeze: bool = False,
        tile_size: int = 128,
        min_bucket: int = 8,
    ) -> None:
        super().__init__()
        if activation not in _SUPPORTED_ACTIVATIONS:
            raise ValueError(
                f"unsupported activation {activation!r}; expected one of {_SUPPORTED_ACTIVATIONS}"
            )
        num_experts = len(ups)
        if num_experts < 1:
            raise ValueError("ups must contain at least 1 expert")
        if len(downs) != num_experts:
            raise ValueError(f"len(downs)={len(downs)} != len(ups)={num_experts}")
        if activation == "swiglu":
            if gates is None or len(gates) != num_experts:
                raise ValueError(f"activation='swiglu' requires gates with length {num_experts}")
        elif gates is not None:
            raise ValueError("activation='relu2' is gateless: gates must be None")
        if int(top_k) < 1 or int(hidden_size) < 1 or int(intermediate_size) < 1:
            raise ValueError("top_k, hidden_size, and intermediate_size must all be >= 1")
        if int(tile_size) < 1 or int(min_bucket) < 1:
            raise ValueError("tile_size and min_bucket must be >= 1")

        self.gates = gates
        self.ups = ups
        self.downs = downs
        self.num_experts = num_experts
        self.top_k = int(top_k)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.activation = str(activation)
        self.freeze = bool(freeze)
        self.tile_size = int(tile_size)
        self.min_bucket = int(min_bucket)

        svh_up_init = _extract_svh_bank(ups, self.intermediate_size)
        svh_down_init = _extract_svh_bank(downs, self.hidden_size)
        if self.activation == "swiglu" and gates is not None:
            svh_gate_init = _extract_svh_bank(gates, self.intermediate_size)
            self.svh_gate: nn.Parameter | None = nn.Parameter(svh_gate_init)
        else:
            self.register_parameter("svh_gate", None)
        self.svh_up = nn.Parameter(svh_up_init)
        self.svh_down = nn.Parameter(svh_down_init)
        self.register_buffer(
            "last_expert_hits",
            torch.zeros(num_experts, dtype=torch.int64, device=svh_up_init.device),
            persistent=False,
        )

        if self.freeze:
            self.svh_up.requires_grad_(False)
            self.svh_down.requires_grad_(False)
            if self.svh_gate is not None:
                self.svh_gate.requires_grad_(False)
            for mod_list in (self.gates, self.ups, self.downs):
                if mod_list is None:
                    continue
                for mod in mod_list:
                    for p in mod.parameters():
                        p.requires_grad_(False)

    @_no_grad
    def sync_svh_to_experts(self) -> int:
        """Copy packed ``svh_*`` masters back into per-expert ``.svh`` parameters."""
        pairs = ((self.gates, self.svh_gate), (self.ups, self.svh_up), (self.downs, self.svh_down))
        synced = 0
        for mod_list, bank in pairs:
            if mod_list is None or bank is None:
                continue
            for e, mod in enumerate(mod_list):
                svh = getattr(mod, "svh", None)
                if isinstance(svh, torch.Tensor):
                    svh.copy_(bank[e].to(device=svh.device, dtype=svh.dtype))
                    synced += 1
        return synced

    @_no_grad
    def sync_svh_from_experts(self) -> int:
        """Copy per-expert ``.svh`` parameters into packed ``svh_*`` masters."""
        pairs = ((self.gates, self.svh_gate), (self.ups, self.svh_up), (self.downs, self.svh_down))
        synced = 0
        for mod_list, bank in pairs:
            if mod_list is None or bank is None:
                continue
            for e, mod in enumerate(mod_list):
                svh = getattr(mod, "svh", None)
                if isinstance(svh, torch.Tensor):
                    bank[e].copy_(svh.detach().to(device=bank.device, dtype=bank.dtype))
                    synced += 1
        return synced

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        if hidden_states.dim() == 3:
            bsz, seqlen, hdim = orig_shape
            h2d = hidden_states.reshape(bsz * seqlen, hdim)
            idx2d = top_k_index.reshape(bsz * seqlen, -1)
            w2d = top_k_weights.reshape(bsz * seqlen, -1)
        elif hidden_states.dim() == 2:
            h2d = hidden_states
            idx2d = top_k_index
            w2d = top_k_weights
        else:
            raise ValueError(
                f"hidden_states must be 2-D or 3-D, got shape {tuple(hidden_states.shape)}"
            )
        out2d = bucketed_reconstruct_moe(
            h2d,
            idx2d,
            w2d,
            svh_gate=self.svh_gate,
            svh_up=self.svh_up,
            svh_down=self.svh_down,
            gate_layers=self.gates,
            up_layers=self.ups,
            down_layers=self.downs,
            activation=self.activation,
            tile_size=self.tile_size,
            min_bucket=self.min_bucket,
            hits_out=self.last_expert_hits,
        )
        return out2d.reshape(orig_shape) if hidden_states.dim() == 3 else out2d


class LatentMoEWrapper(_NNModule):
    """Wrapper applying ``fc1_latent_proj -> RoutedMoEEXL3Bank -> fc2_latent_proj``."""

    def __init__(
        self,
        fc1_latent_proj: nn.Module,
        moe_bank: RoutedMoEEXL3Bank,
        fc2_latent_proj: nn.Module,
    ) -> None:
        super().__init__()
        self.fc1_latent_proj = fc1_latent_proj
        self.moe_bank = moe_bank
        self.fc2_latent_proj = fc2_latent_proj

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        latent = self.fc1_latent_proj(hidden_states)
        routed = self.moe_bank(latent, top_k_index, top_k_weights)
        return self.fc2_latent_proj(routed)


def select_hot_expert_mask(
    cumulative_hits: torch.Tensor, keep_fraction: float = 0.5
) -> torch.Tensor:
    """Return deterministic bool mask keeping top ``ceil(E * keep_fraction)`` experts.

    Ties are broken by lowest expert index.
    """
    if cumulative_hits.dim() != 1 or cumulative_hits.numel() < 1:
        raise ValueError(
            f"cumulative_hits must be a non-empty 1-D tensor, got shape {tuple(cumulative_hits.shape)}"
        )
    frac = float(keep_fraction)
    if not (0.0 < frac <= 1.0):
        raise ValueError(
            f"keep_fraction must satisfy 0 < keep_fraction <= 1, got {keep_fraction!r}"
        )
    num_experts = int(cumulative_hits.numel())
    keep_k = min(num_experts, max(1, math.ceil(num_experts * frac)))
    hits_cpu = cumulative_hits.detach().to(device="cpu", dtype=torch.int64).tolist()
    ranked = sorted(range(num_experts), key=lambda i: (-int(hits_cpu[i]), i))
    mask = torch.zeros(num_experts, dtype=torch.bool, device=cumulative_hits.device)
    selected = torch.tensor(ranked[:keep_k], dtype=torch.long, device=cumulative_hits.device)
    mask[selected] = True
    return mask


class SparseMaskedExpertAdamW:
    """Sparse-masked GPU AdamW with anchored L2 regularization for routed expert ``.svh`` banks.

    Cold experts (``hits < min_hits`` or excluded by ``hot_expert_mask``) receive zero
    update, zero step-counter increment, zero moment decay, and zero anchored-L2 drift.
    When ``hot_expert_mask`` is supplied, optimizer moments and anchors are allocated only
    for the ``E_hot`` active experts.
    """

    def __init__(
        self,
        param_specs: list[dict[str, Any]],
        *,
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        anchor_l2: float = 1e-2,
        min_hits: int = 64,
        relu2_up_lr_scale: float = 0.5,
        hot_expert_mask: torch.Tensor | None = None,
    ) -> None:
        if not param_specs:
            raise ValueError("param_specs must be non-empty")
        if float(lr) < 0.0:
            raise ValueError(f"lr must be >= 0, got {lr!r}")
        beta1, beta2 = float(betas[0]), float(betas[1])
        if not (0.0 <= beta1 < 1.0 and 0.0 <= beta2 < 1.0):
            raise ValueError(f"betas must be in [0, 1), got {betas!r}")
        if float(eps) <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps!r}")
        if float(anchor_l2) < 0.0:
            raise ValueError(f"anchor_l2 must be >= 0, got {anchor_l2!r}")
        if int(min_hits) < 0:
            raise ValueError(f"min_hits must be >= 0, got {min_hits!r}")
        if float(relu2_up_lr_scale) < 0.0:
            raise ValueError(f"relu2_up_lr_scale must be >= 0, got {relu2_up_lr_scale!r}")

        self.lr = float(lr)
        self.betas = (beta1, beta2)
        self.eps = float(eps)
        self.anchor_l2 = float(anchor_l2)
        self.min_hits = int(min_hits)
        self.relu2_up_lr_scale = float(relu2_up_lr_scale)

        first_param = param_specs[0].get("param")
        if not isinstance(first_param, torch.Tensor) or first_param.dim() != 2:
            raise ValueError("each param_spec['param'] must be a 2-D [E, D] Tensor/Parameter")
        self.num_experts = int(first_param.shape[0])

        if hot_expert_mask is not None:
            if hot_expert_mask.dtype != torch.bool or tuple(hot_expert_mask.shape) != (
                self.num_experts,
            ):
                raise ValueError(
                    f"hot_expert_mask must be BoolTensor of shape {(self.num_experts,)}, "
                    f"got dtype={hot_expert_mask.dtype}, shape={tuple(hot_expert_mask.shape)}"
                )
            self.hot_expert_mask: torch.Tensor | None = hot_expert_mask.detach().clone()
            self.hot_indices: torch.Tensor | None = torch.nonzero(
                self.hot_expert_mask, as_tuple=False
            ).reshape(-1)
            tracked_count = int(self.hot_indices.numel())
        else:
            self.hot_expert_mask = None
            self.hot_indices = None
            tracked_count = self.num_experts

        self.tracked_experts = tracked_count
        self.step_e = torch.zeros(tracked_count, dtype=torch.int64, device=first_param.device)
        self._entries: list[dict[str, Any]] = []
        self.state: dict[torch.Tensor, dict[str, torch.Tensor]] = {}

        for spec in param_specs:
            param = spec.get("param")
            if not isinstance(param, torch.Tensor) or param.dim() != 2:
                raise ValueError("each param_spec['param'] must be a 2-D [E, D] Tensor/Parameter")
            if int(param.shape[0]) != self.num_experts:
                raise ValueError(
                    f"all param_specs must share num_experts={self.num_experts}, "
                    f"got {int(param.shape[0])}"
                )
            role = str(spec.get("role", ""))
            if role not in _SUPPORTED_ROLES:
                raise ValueError(f"invalid role {role!r}; expected one of {_SUPPORTED_ROLES}")
            activation = str(spec.get("activation", "swiglu"))
            if activation not in _SUPPORTED_ACTIVATIONS:
                raise ValueError(
                    f"invalid activation {activation!r}; expected one of {_SUPPORTED_ACTIVATIONS}"
                )
            spec_lr = float(spec.get("lr", self.lr))
            spec_anchor_l2 = float(spec.get("anchor_l2", self.anchor_l2))
            if spec_lr < 0.0:
                raise ValueError(f"spec lr must be >= 0, got {spec_lr!r}")
            if spec_anchor_l2 < 0.0:
                raise ValueError(f"spec anchor_l2 must be >= 0, got {spec_anchor_l2!r}")

            raw_anchor = spec.get("anchor")
            if raw_anchor is None:
                full_anchor = param.detach().float()
            else:
                if tuple(raw_anchor.shape) != tuple(param.shape):
                    raise ValueError(
                        f"anchor shape {tuple(raw_anchor.shape)} != param shape {tuple(param.shape)}"
                    )
                full_anchor = raw_anchor.detach().to(device=param.device, dtype=torch.float32)

            if self.hot_indices is not None:
                hot_dev = self.hot_indices.to(device=param.device)
                anchor_tracked = full_anchor.index_select(0, hot_dev).clone()
            else:
                anchor_tracked = full_anchor.clone()

            dim = int(param.shape[1])
            exp_avg = torch.zeros((tracked_count, dim), dtype=torch.float32, device=param.device)
            exp_avg_sq = torch.zeros((tracked_count, dim), dtype=torch.float32, device=param.device)
            entry_step_e = torch.zeros(tracked_count, dtype=torch.int64, device=param.device)

            entry = {
                "param": param,
                "role": role,
                "activation": activation,
                "lr": spec_lr,
                "anchor_l2": spec_anchor_l2,
                "anchor": anchor_tracked,
                "exp_avg": exp_avg,
                "exp_avg_sq": exp_avg_sq,
                "step_e": entry_step_e,
            }
            self._entries.append(entry)
            self.state[param] = {
                "anchor": anchor_tracked,
                "exp_avg": exp_avg,
                "exp_avg_sq": exp_avg_sq,
                "step_e": entry_step_e,
            }

    @_no_grad
    def _select_active_indices(
        self, expert_hits: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if tuple(expert_hits.shape) != (self.num_experts,):
            raise ValueError(
                f"expert_hits shape {tuple(expert_hits.shape)} != {(self.num_experts,)}"
            )
        hits_i64 = expert_hits.detach().to(torch.int64)
        eligible = hits_i64 >= self.min_hits
        if self.hot_indices is not None and self.hot_expert_mask is not None:
            hot_dev = self.hot_indices.to(device=eligible.device)
            active_tracked_mask = eligible.index_select(0, hot_dev)
            active_tracked_idx = torch.nonzero(active_tracked_mask, as_tuple=False).reshape(-1)
            active_expert_ids = hot_dev.index_select(0, active_tracked_idx)
        else:
            active_tracked_idx = torch.nonzero(eligible, as_tuple=False).reshape(-1)
            active_expert_ids = active_tracked_idx
        return active_expert_ids, active_tracked_idx

    @_no_grad
    def has_finite_active_grads(self, expert_hits: torch.Tensor) -> bool:
        """Pre-check whether all eligible active expert gradients (including anchor L2) are finite."""
        active_expert_ids, active_tracked_idx = self._select_active_indices(expert_hits)
        if int(active_expert_ids.numel()) == 0:
            return True
        sq_norm = 0.0
        for entry in self._entries:
            param = entry["param"]
            if param.grad is None:
                continue
            dev = param.device
            exp_idx = active_expert_ids.to(device=dev)
            trk_idx = active_tracked_idx.to(device=dev)
            g_act = param.grad.detach().index_select(0, exp_idx).float()
            lam = float(entry["anchor_l2"])
            if lam != 0.0:
                p_act = param.detach().index_select(0, exp_idx).float()
                a_act = entry["anchor"].index_select(0, trk_idx)
                g_act = g_act + lam * (p_act - a_act)
            if not torch.isfinite(g_act).all().item():
                return False
            sq_norm += float(g_act.pow(2).sum().item())
        return math.isfinite(sq_norm)

    @_no_grad
    def step(
        self,
        expert_hits: torch.Tensor,
        *,
        grad_clip: float = 0.5,
        lr_scale: float = 1.0,
    ) -> dict[str, Any]:
        """Run one sparse-masked anchored AdamW update over eligible active experts."""
        active_expert_ids, active_tracked_idx = self._select_active_indices(expert_hits)

        n_active = int(active_expert_ids.numel())
        n_cold = self.num_experts - n_active
        if n_active == 0:
            return {
                "stepped": False,
                "reason": "no_active_experts",
                "active_experts": 0,
                "cold_experts": n_cold,
                "grad_norm": 0.0,
            }

        active_grads: list[tuple[dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor]] = []
        sq_norm = 0.0
        for entry in self._entries:
            param = entry["param"]
            if param.grad is None:
                continue
            dev = param.device
            exp_idx = active_expert_ids.to(device=dev)
            trk_idx = active_tracked_idx.to(device=dev)
            g_act = param.grad.detach().index_select(0, exp_idx).float()
            lam = float(entry["anchor_l2"])
            if lam != 0.0:
                p_act = param.detach().index_select(0, exp_idx).float()
                a_act = entry["anchor"].index_select(0, trk_idx)
                g_act = g_act + lam * (p_act - a_act)
            if not torch.isfinite(g_act).all().item():
                return {
                    "stepped": False,
                    "reason": "non_finite_grad",
                    "active_experts": n_active,
                    "cold_experts": n_cold,
                    "grad_norm": float("nan"),
                }
            sq_norm += float(g_act.pow(2).sum().item())
            active_grads.append((entry, exp_idx, trk_idx, g_act))

        if not active_grads:
            return {
                "stepped": False,
                "reason": "no_grad",
                "active_experts": n_active,
                "cold_experts": n_cold,
                "grad_norm": 0.0,
            }
        if not math.isfinite(sq_norm):
            return {
                "stepped": False,
                "reason": "non_finite_grad",
                "active_experts": n_active,
                "cold_experts": n_cold,
                "grad_norm": float("nan"),
            }

        grad_norm = math.sqrt(sq_norm)
        clip_f = float(grad_clip)
        clip_coef = min(1.0, clip_f / grad_norm) if (clip_f > 0.0 and grad_norm > 0.0) else 1.0
        beta1, beta2 = self.betas
        lr_scale_f = float(lr_scale)

        step_trk_shared = active_tracked_idx.to(device=self.step_e.device)
        self.step_e.index_add_(
            0, step_trk_shared, torch.ones_like(step_trk_shared, dtype=torch.int64)
        )

        for entry, exp_idx, trk_idx, g_act in active_grads:
            if clip_coef < 1.0:
                g_act = g_act * clip_coef
            param = entry["param"]
            entry["step_e"].index_add_(0, trk_idx, torch.ones_like(trk_idx, dtype=torch.int64))
            step_vec = entry["step_e"].index_select(0, trk_idx).float()

            m_old = entry["exp_avg"].index_select(0, trk_idx)
            v_old = entry["exp_avg_sq"].index_select(0, trk_idx)
            m_new = m_old * beta1 + g_act * (1.0 - beta1)
            v_new = v_old * beta2 + g_act.pow(2) * (1.0 - beta2)
            entry["exp_avg"].index_copy_(0, trk_idx, m_new)
            entry["exp_avg_sq"].index_copy_(0, trk_idx, v_new)

            role_scale = (
                self.relu2_up_lr_scale
                if (entry["activation"] == "relu2" and entry["role"] == "up")
                else 1.0
            )
            eff_lr = float(entry["lr"]) * lr_scale_f * role_scale
            bc1 = 1.0 - (beta1**step_vec)
            bc2 = 1.0 - (beta2**step_vec)
            step_size = (eff_lr / bc1).unsqueeze(-1)
            denom = (v_new.sqrt() / bc2.sqrt().unsqueeze(-1)) + self.eps
            p_old = param.detach().index_select(0, exp_idx).float()
            p_new = (p_old - step_size * (m_new / denom)).to(param.dtype)
            param.index_copy_(0, exp_idx, p_new)

        return {
            "stepped": True,
            "active_experts": n_active,
            "cold_experts": n_cold,
            "grad_norm": grad_norm,
        }

    def zero_grad(self, set_to_none: bool = True) -> None:
        for entry in self._entries:
            param = entry["param"]
            if set_to_none:
                param.grad = None
            elif param.grad is not None:
                param.grad.detach_()
                param.grad.zero_()

    def state_dict(self) -> dict[str, Any]:
        return {
            "config": {
                "lr": self.lr,
                "betas": list(self.betas),
                "eps": self.eps,
                "anchor_l2": self.anchor_l2,
                "min_hits": self.min_hits,
                "relu2_up_lr_scale": self.relu2_up_lr_scale,
                "num_experts": self.num_experts,
                "tracked_experts": self.tracked_experts,
            },
            "hot_expert_mask": (
                self.hot_expert_mask.detach().clone() if self.hot_expert_mask is not None else None
            ),
            "step_e": self.step_e.detach().clone(),
            "entries": [
                {
                    "role": e["role"],
                    "activation": e["activation"],
                    "lr": e["lr"],
                    "anchor_l2": e["anchor_l2"],
                    "anchor": e["anchor"].detach().clone(),
                    "exp_avg": e["exp_avg"].detach().clone(),
                    "exp_avg_sq": e["exp_avg_sq"].detach().clone(),
                    "step_e": e["step_e"].detach().clone(),
                }
                for e in self._entries
            ],
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        cfg = state_dict["config"]
        if int(cfg["num_experts"]) != self.num_experts:
            raise ValueError(
                f"state num_experts={cfg['num_experts']} != optimizer num_experts={self.num_experts}"
            )
        if int(cfg["tracked_experts"]) != self.tracked_experts:
            raise ValueError(
                f"state tracked_experts={cfg['tracked_experts']} != "
                f"optimizer tracked_experts={self.tracked_experts}"
            )
        saved_entries = state_dict["entries"]
        if len(saved_entries) != len(self._entries):
            raise ValueError(
                f"state has {len(saved_entries)} entries != optimizer {len(self._entries)}"
            )
        saved_mask = state_dict.get("hot_expert_mask")
        if (saved_mask is None) != (self.hot_expert_mask is None):
            raise ValueError("state hot_expert_mask presence does not match optimizer")
        if saved_mask is not None and self.hot_expert_mask is not None:
            if not torch.equal(saved_mask.to(self.hot_expert_mask.device), self.hot_expert_mask):
                raise ValueError("state hot_expert_mask does not match optimizer hot_expert_mask")

        self.lr = float(cfg["lr"])
        b0, b1 = cfg["betas"]
        self.betas = (float(b0), float(b1))
        self.eps = float(cfg["eps"])
        self.anchor_l2 = float(cfg["anchor_l2"])
        self.min_hits = int(cfg["min_hits"])
        self.relu2_up_lr_scale = float(cfg["relu2_up_lr_scale"])
        self.step_e.copy_(state_dict["step_e"].to(device=self.step_e.device, dtype=torch.int64))

        for entry, saved in zip(self._entries, saved_entries, strict=True):
            for key in ("anchor", "exp_avg", "exp_avg_sq", "step_e"):
                dst = entry[key]
                src = saved[key]
                if tuple(src.shape) != tuple(dst.shape):
                    raise ValueError(
                        f"state entry {key} shape {tuple(src.shape)} != expected {tuple(dst.shape)}"
                    )
                dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
            entry["role"] = str(saved["role"])
            entry["activation"] = str(saved["activation"])
            entry["lr"] = float(saved["lr"])
            entry["anchor_l2"] = float(saved["anchor_l2"])
