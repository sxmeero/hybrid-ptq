"""24 GB-safe diagonal output Hessian (``hout_diag``) capture for ExLlamaV3 ``--out_scales yaqa``.

Hardened against the four single-GPU capture blockers (H1-H4):
  * H1 (Host RAM & 1-row GPU execution): calibration rows run in micro-batches of 8-16 rows,
    executing strictly 1 sequence (``1 x T``) at a time on GPU with ``p.requires_grad_(False)``
    on ALL layer parameters so zero weight-gradient (``dW``) buffers are ever allocated.
  * H2 (Unrolled 3-D stacked MoE experts): supports both standard ``nn.Linear`` submodules and
    stacked 3-D MoE parameters (``gate_up_proj`` / ``up_proj`` / ``down_proj``), unrolling
    per-expert squared output gradients into exact ExLlamaV3 keys:
    ``{prefix}.experts.{e}.{gate_proj,up_proj,down_proj}`` (both gated SwiGLU and gateless relu2).
  * H3 (Multi-sample empirical Fisher & chunked ``lm_head``): evaluates ``lm_head`` in chunks
    (``chunk_rows <= 64``), masks padded vocab via ``kld_utils.mask_padded_vocab``, draws
    ``n_samples = 4`` Monte Carlo targets from ``softmax(logits)``, and computes the exact
    ``1 / sqrt(n_samples)`` empirical Fisher gradient ``dL / d_hidden``.
  * H4 (Exact ExLlamaV3 disk schema): writes one ``{key}.safetensors`` file per linear containing
    ONLY a 1-D finite non-negative FP32 ``"hout_diag"`` tensor (strictly NO ``"hin"`` key, which
    would trigger ``convert_model.py`` precomputed ``state=None`` mode!).
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import inspect
import json
import math
import re
import threading
from collections.abc import Callable
from pathlib import Path

from .atomic_io import atomic_save_file, atomic_write_text

HOUT_SCHEMA = "exllamav3_hout_diag_v1"
_KEY_SAFE_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_RECORDER_LOCAL = threading.local()

DRY_RUN_PRESETS: dict[str, dict] = {
    "qwen38_27b": {
        "n_layers": 64,
        "hidden_size": 5120,
        "n_streams": 1,
        "max_layer_params": 375_000_000,
        "n_experts": 0,
        "expert_inter": 0,
        "vocab_size": 248320,
        "gated_moe": True,
    },
    "qwen4_35b_a3b": {
        "n_layers": 40,
        "hidden_size": 2048,
        "n_streams": 4,
        "max_layer_params": 822_000_000,
        "n_experts": 256,
        "expert_inter": 512,
        "vocab_size": 248320,
        "gated_moe": True,
    },
    "bolt_74b": {
        "n_layers": 52,
        "hidden_size": 4096,
        "n_streams": 1,
        "max_layer_params": 3_000_000_000,
        "n_experts": 496,
        "expert_inter": 1536,
        "vocab_size": 248320,
        "gated_moe": False,
    },
}


def _require_pos_int(name: str, val: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
        raise ValueError(f"{name} must be a positive integer, got {val!r}")
    return val


def _require_nonneg_int(name: str, val: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {val!r}")
    return val


def _validate_diag_key(key: str) -> str:
    if not key or not isinstance(key, str):
        raise ValueError(f"invalid hout_diag key: {key!r}")
    if ".." in key or "/" in key or "\\" in key or not _KEY_SAFE_RE.match(key):
        raise ValueError(f"unsafe hout_diag key for filename: {key!r}")
    return key


def estimate_hout_capture_memory(
    n_layers: int,
    hidden_size: int,
    seq_len: int,
    micro_batch_rows: int = 8,
    n_streams: int = 1,
    max_layer_params: int = 0,
    n_experts: int = 0,
    expert_inter: int = 0,
    *,
    vocab_size: int = 248320,
    lm_head_chunk_rows: int = 64,
    dtype_bytes: int = 2,
    gated_moe: bool = True,
    host_cap_gb: float = 25.0,
    vram_cap_gb: float = 20.0,
) -> dict:
    """Estimate exact host boundary RAM and peak single-row GPU VRAM for ``hout_diag`` capture."""
    nl = _require_pos_int("n_layers", n_layers)
    hs = _require_pos_int("hidden_size", hidden_size)
    sl = _require_pos_int("seq_len", seq_len)
    mb = _require_pos_int("micro_batch_rows", micro_batch_rows)
    ns = _require_pos_int("n_streams", n_streams)
    mlp = _require_nonneg_int("max_layer_params", max_layer_params)
    ne = _require_nonneg_int("n_experts", n_experts)
    ei = _require_nonneg_int("expert_inter", expert_inter)
    vs = _require_pos_int("vocab_size", vocab_size)
    cr = _require_pos_int("lm_head_chunk_rows", lm_head_chunk_rows)
    db = _require_pos_int("dtype_bytes", dtype_bytes)
    if not math.isfinite(float(host_cap_gb)) or float(host_cap_gb) <= 0.0:
        raise ValueError(f"host_cap_gb must be positive finite, got {host_cap_gb!r}")
    if not math.isfinite(float(vram_cap_gb)) or float(vram_cap_gb) <= 0.0:
        raise ValueError(f"vram_cap_gb must be positive finite, got {vram_cap_gb!r}")

    # Exact host boundary tensor storage: [n_layers, micro_batch_rows, seq_len, hidden, n_streams]
    host_boundary_bytes = nl * mb * sl * hs * ns * db
    host_grad_boundary_bytes = mb * sl * hs * ns * db
    # FP32 diagonal accumulators on CPU (attention + MLP/experts output dims)
    expert_out_dims = ne * (((2 if gated_moe else 1) * ei) + hs) if (ne > 0 and ei > 0) else 4 * hs
    host_accum_bytes = nl * (4 * hs + expert_out_dims) * 4
    host_total_bytes = host_boundary_bytes + host_grad_boundary_bytes + host_accum_bytes

    if mlp > 0:
        eff_layer_params = mlp
    elif ne > 0 and ei > 0:
        proj_mult = 3 if gated_moe else 2
        eff_layer_params = 8 * hs * hs + ne * proj_mult * hs * ei
    else:
        eff_layer_params = 8 * hs * hs + 3 * hs * int(3.5 * hs)

    # Single BF16/FP16 layer resident on GPU; p.requires_grad_(False) -> strictly 0 dW bytes
    layer_weights_bytes = eff_layer_params * db
    weight_grad_bytes = 0
    # 1 x seq_len forward+backward activation working set (conservative multiplier = 32 streams)
    activation_bytes = 32 * sl * hs * ns * db
    layer_vram_bytes = layer_weights_bytes + activation_bytes

    # Chunked lm_head phase runs after unloading trunk layers: weights + logits/probs/grad chunk
    lm_head_weights_bytes = vs * hs * db
    lm_head_chunk_bytes = cr * vs * 4 * 3 + sl * hs * 4
    lm_head_vram_bytes = lm_head_weights_bytes + lm_head_chunk_bytes

    # Full-model BF16/FP16 CPU weight bytes (if loaded whole via from_pretrained(device_map="cpu"))
    full_model_weight_bytes = nl * eff_layer_params * db + vs * hs * db
    streaming_host_total_bytes = host_total_bytes + eff_layer_params * db
    full_cpu_load_total_bytes = host_total_bytes + full_model_weight_bytes

    driver_overhead_bytes = 512_000_000  # 0.5 GB CUDA context / allocator headroom
    peak_vram_bytes = max(layer_vram_bytes, lm_head_vram_bytes) + driver_overhead_bytes

    host_boundary_gb = round(host_boundary_bytes / 1e9, 4)
    host_total_gb = round(host_total_bytes / 1e9, 4)
    streaming_host_total_gb = round(streaming_host_total_bytes / 1e9, 4)
    full_cpu_load_host_gb = round(full_cpu_load_total_bytes / 1e9, 4)
    peak_vram_gb = round(peak_vram_bytes / 1e9, 4)
    fits_host = bool(streaming_host_total_gb <= float(host_cap_gb) + 1e-9)
    fits_full_cpu_load = bool(full_cpu_load_host_gb <= float(host_cap_gb) + 1e-9)
    fits_vram = bool(peak_vram_gb <= float(vram_cap_gb) + 1e-9)

    return {
        "n_layers": nl,
        "hidden_size": hs,
        "seq_len": sl,
        "micro_batch_rows": mb,
        "n_streams": ns,
        "max_layer_params": int(eff_layer_params),
        "n_experts": ne,
        "expert_inter": ei,
        "vocab_size": vs,
        "lm_head_chunk_rows": cr,
        "dtype_bytes": db,
        "gated_moe": bool(gated_moe),
        "host_boundary_bytes": int(host_boundary_bytes),
        "host_boundary_gb": host_boundary_gb,
        "host_boundary_gib": round(host_boundary_bytes / float(1024**3), 4),
        "host_grad_boundary_bytes": int(host_grad_boundary_bytes),
        "host_accum_bytes": int(host_accum_bytes),
        "host_total_bytes": int(host_total_bytes),
        "host_total_gb": host_total_gb,
        "streaming_host_total_gb": streaming_host_total_gb,
        "full_model_weight_gb": round(full_model_weight_bytes / 1e9, 4),
        "full_cpu_load_host_gb": full_cpu_load_host_gb,
        "fits_full_cpu_load": fits_full_cpu_load,
        "layer_weights_bytes": int(layer_weights_bytes),
        "layer_weights_gb": round(layer_weights_bytes / 1e9, 4),
        "weight_grad_bytes": weight_grad_bytes,
        "activation_bytes": int(activation_bytes),
        "activation_gb": round(activation_bytes / 1e9, 4),
        "lm_head_weights_bytes": int(lm_head_weights_bytes),
        "lm_head_chunk_bytes": int(lm_head_chunk_bytes),
        "lm_head_vram_bytes": int(lm_head_vram_bytes),
        "peak_vram_bytes": int(peak_vram_bytes),
        "peak_vram_gb": peak_vram_gb,
        "peak_vram_gib": round(peak_vram_bytes / float(1024**3), 4),
        "host_cap_gb": float(host_cap_gb),
        "vram_cap_gb": float(vram_cap_gb),
        "fits_host_ram": fits_host,
        "fits_vram": fits_vram,
        "fits_24gb": bool(fits_host and fits_vram),
    }


def _accum_diag(accum: dict, key: str, diag_sq) -> None:
    import torch

    k = _validate_diag_key(key)
    vec = diag_sq.detach().float().cpu().contiguous()
    if vec.ndim != 1 or vec.numel() == 0:
        raise ValueError(f"{k}: expected non-empty 1-D diag tensor, got shape {tuple(vec.shape)}")
    if not torch.isfinite(vec).all().item():
        raise ValueError(f"{k}: non-finite values in hout_diag accumulation")
    if (vec < 0).any().item():
        raise ValueError(f"{k}: negative values in hout_diag accumulation")
    if k in accum:
        if accum[k].shape != vec.shape:
            raise ValueError(f"{k}: shape mismatch {tuple(accum[k].shape)} vs {tuple(vec.shape)}")
        accum[k].add_(vec)
    else:
        accum[k] = vec.clone()


def _reduce_expert_grad_sq(
    grad,
    *,
    expert_dim: int = 0,
    split_dim: int = -1,
    expert_ids=None,
    n_experts: int | None = None,
) -> dict[int, object]:
    """Reduce gradient tensor into ``{expert_idx: 1-D FP32 sum(g^2)}`` on CPU."""
    import torch

    if isinstance(grad, dict):
        out: dict[int, torch.Tensor] = {}
        for e, g in grad.items():
            gf = g.detach().float()
            out[int(e)] = (gf * gf).reshape(-1, gf.shape[-1]).sum(dim=0).cpu()
        return out
    if isinstance(grad, (list, tuple)):
        out = {}
        for e, g in enumerate(grad):
            if g is None:
                continue
            gf = g.detach().float()
            out[e] = (gf * gf).reshape(-1, gf.shape[-1]).sum(dim=0).cpu()
        return out
    if not isinstance(grad, torch.Tensor):
        raise TypeError(f"unsupported expert grad container: {type(grad).__name__}")

    gf = grad.detach().float()
    if expert_ids is not None:
        if gf.ndim < 2:
            raise ValueError(f"expected >=2-D grad with expert_ids, got {tuple(gf.shape)}")
        flat_g = gf.reshape(-1, gf.shape[-1])
        flat_ids = expert_ids.detach().reshape(-1).long()
        if flat_ids.shape[0] != flat_g.shape[0]:
            raise ValueError(
                f"expert_ids length {flat_ids.shape[0]} != grad rows {flat_g.shape[0]}"
            )
        out_dim = int(flat_g.shape[-1])
        if n_experts is None:
            e_count = int(flat_ids.max().item()) + 1 if flat_ids.numel() else 0
        else:
            e_count = int(n_experts)
        sq = flat_g * flat_g
        buf = torch.zeros((e_count, out_dim), dtype=torch.float32, device=sq.device)
        buf.index_add_(0, flat_ids, sq)
        buf_cpu = buf.cpu()
        return {int(e): buf_cpu[int(e)] for e in torch.unique(flat_ids).tolist()}

    if gf.ndim < 2:
        raise ValueError(
            f"expected >=2-D stacked expert grad tensor [E, ..., D], got {tuple(gf.shape)}"
        )
    ed = expert_dim if expert_dim >= 0 else gf.ndim + expert_dim
    sd = split_dim if split_dim >= 0 else gf.ndim + split_dim
    if ed == sd:
        raise ValueError(f"expert_dim ({expert_dim}) and split_dim ({split_dim}) must differ")
    reduce_axes = tuple(ax for ax in range(gf.ndim) if ax not in (ed, sd))
    sq = gf * gf
    if reduce_axes:
        sq = sq.sum(dim=reduce_axes)
    if ed > sd:
        sq = sq.transpose(0, 1)
    sq_cpu = sq.cpu().contiguous()
    return {e: sq_cpu[e] for e in range(int(sq_cpu.shape[0]))}


def unroll_stacked_expert_hout(
    prefix: str,
    expert_grad_outputs: dict,
    accum: dict,
    *,
    gated: bool = True,
    expert_dim: int = 0,
    split_dim: int = -1,
    expert_ids=None,
    n_experts: int | None = None,
) -> list[str]:
    """Unroll stacked 3-D MoE output gradients into ExLlamaV3 per-expert ``hout_diag`` keys.

    Maps:
      * ``gate_up_proj`` (when ``gated=True``) -> split in half into
        ``{prefix}.experts.{e}.gate_proj`` and ``{prefix}.experts.{e}.up_proj``
      * ``up_proj`` -> ``{prefix}.experts.{e}.up_proj``
      * ``down_proj`` -> ``{prefix}.experts.{e}.down_proj``
    """
    if not prefix or not isinstance(prefix, str):
        raise ValueError(f"invalid MoE layer prefix: {prefix!r}")
    clean_prefix = prefix.rstrip(".")
    if clean_prefix.endswith(".experts"):
        clean_prefix = clean_prefix[: -len(".experts")]
    updated: list[str] = []

    for role, grad in expert_grad_outputs.items():
        per_e_ids = expert_ids.get(role) if isinstance(expert_ids, dict) else expert_ids
        per_expert = _reduce_expert_grad_sq(
            grad,
            expert_dim=expert_dim,
            split_dim=split_dim,
            expert_ids=per_e_ids,
            n_experts=n_experts,
        )
        if role == "gate_up_proj":
            if not gated:
                raise ValueError(
                    f"{clean_prefix}: received 'gate_up_proj' with gated=False; "
                    "gateless MoE should supply 'up_proj'"
                )
            for e, diag_sq in sorted(per_expert.items()):
                if diag_sq.numel() % 2 != 0:
                    raise ValueError(
                        f"{clean_prefix}.experts.{e}.gate_up_proj output dim "
                        f"{diag_sq.numel()} is not divisible by 2"
                    )
                g_sq, u_sq = diag_sq.chunk(2, dim=0)
                k_gate = f"{clean_prefix}.experts.{e}.gate_proj"
                k_up = f"{clean_prefix}.experts.{e}.up_proj"
                _accum_diag(accum, k_gate, g_sq)
                _accum_diag(accum, k_up, u_sq)
                updated.extend([k_gate, k_up])
        elif role == "up_proj":
            for e, diag_sq in sorted(per_expert.items()):
                k_up = f"{clean_prefix}.experts.{e}.up_proj"
                _accum_diag(accum, k_up, diag_sq)
                updated.append(k_up)
        elif role == "down_proj":
            for e, diag_sq in sorted(per_expert.items()):
                k_down = f"{clean_prefix}.experts.{e}.down_proj"
                _accum_diag(accum, k_down, diag_sq)
                updated.append(k_down)
        else:
            raise ValueError(
                f"{clean_prefix}: unsupported stacked expert role {role!r}; "
                "expected 'gate_up_proj', 'up_proj', or 'down_proj'"
            )
    return updated


@contextlib.contextmanager
def hout_recorder_context(recorder: Callable | None):
    """Install a thread-local recorder callback for stacked MoE output backward hooks."""
    prev = getattr(_RECORDER_LOCAL, "fn", None)
    _RECORDER_LOCAL.fn = recorder
    try:
        yield recorder
    finally:
        _RECORDER_LOCAL.fn = prev


def get_active_hout_recorder() -> Callable | None:
    return getattr(_RECORDER_LOCAL, "fn", None)


def _infer_stacked_out_first(weight_3d, in_dim: int, layout: str = "auto") -> bool:
    if layout == "out_first":
        return True
    if layout == "in_first":
        return False
    if layout != "auto":
        raise ValueError(
            f"weight_layout must be 'auto', 'out_first', or 'in_first', got {layout!r}"
        )
    if weight_3d.ndim != 3:
        raise ValueError(f"expected 3-D stacked expert weight, got {tuple(weight_3d.shape)}")
    d1, d2 = int(weight_3d.shape[1]), int(weight_3d.shape[2])
    if d2 == in_dim and d1 != in_dim:
        return True
    if d1 == in_dim and d2 != in_dim:
        return False
    # Ambiguous square matrix: default to standard PyTorch/F.linear out-first [E, out, in]
    return True


def _apply_stacked_proj(x, w_2d, out_first: bool):
    import torch.nn.functional as F

    if out_first:
        return F.linear(x, w_2d)
    return x @ w_2d


def run_stacked_experts_with_hout(
    experts_mod,
    hidden_states,
    router_indices,
    router_weights,
    prefix: str,
    *,
    gated: bool | None = None,
    activation: str = "silu",
    weight_layout: str = "auto",
    recorder: Callable | None = None,
):
    """Execute stacked 3-D MoE experts while capturing exact per-expert ``hout_diag`` hooks.

    Supports both gated SwiGLU (``gate_up_proj`` + ``down_proj``) and gateless ``relu2``
    (``up_proj`` + ``down_proj``) in either ``[E, out, in]`` or ``[E, in, out]`` layouts.
    Parameters stay frozen (``requires_grad=False``) so zero weight gradients are allocated.
    """
    import torch
    import torch.nn.functional as F

    rec = recorder if recorder is not None else get_active_hout_recorder()
    has_gu = hasattr(experts_mod, "gate_up_proj") and experts_mod.gate_up_proj is not None
    has_up = hasattr(experts_mod, "up_proj") and experts_mod.up_proj is not None
    has_down = hasattr(experts_mod, "down_proj") and experts_mod.down_proj is not None
    if not has_down:
        raise ValueError(f"{prefix}: stacked experts module missing 'down_proj'")
    if gated is None:
        is_gated = has_gu
    else:
        is_gated = bool(gated)
    if is_gated and not has_gu:
        raise ValueError(f"{prefix}: gated=True requires 'gate_up_proj'")
    if (not is_gated) and not has_up:
        raise ValueError(f"{prefix}: gated=False requires 'up_proj'")

    orig_shape = hidden_states.shape
    h_dim = int(orig_shape[-1])
    x_flat = hidden_states.reshape(-1, h_dim)
    idx_flat = router_indices.reshape(x_flat.shape[0], -1).long()
    w_flat = router_weights.reshape(x_flat.shape[0], -1).to(dtype=x_flat.dtype)

    proj_param = experts_mod.gate_up_proj if is_gated else experts_mod.up_proj
    down_param = experts_mod.down_proj
    n_experts = int(proj_param.shape[0])
    proj_out_first = _infer_stacked_out_first(proj_param, h_dim, layout=weight_layout)
    inter_dim = (int(proj_param.shape[1]) if proj_out_first else int(proj_param.shape[2])) // (
        2 if is_gated else 1
    )
    down_out_first = _infer_stacked_out_first(down_param, inter_dim, layout=weight_layout)

    out_flat = torch.zeros_like(x_flat)
    for e in range(n_experts):
        tok_mask = idx_flat == e
        if not tok_mask.any().item():
            continue
        tok_pos, slot_pos = torch.nonzero(tok_mask, as_tuple=True)
        x_e = x_flat.index_select(0, tok_pos)
        rw_e = w_flat[tok_pos, slot_pos].unsqueeze(-1)
        if is_gated:
            gu_e = _apply_stacked_proj(x_e, proj_param[e], proj_out_first)
            if rec is not None and gu_e.requires_grad:
                gu_e.register_hook(lambda g, _e=e: rec(prefix, "gate_up_proj", {_e: g}, gated=True))
            gate_e, up_e = gu_e.chunk(2, dim=-1)
            if activation == "silu":
                act_e = F.silu(gate_e) * up_e
            elif activation == "gelu":
                act_e = F.gelu(gate_e) * up_e
            else:
                raise ValueError(f"unsupported gated activation: {activation!r}")
        else:
            u_e = _apply_stacked_proj(x_e, proj_param[e], proj_out_first)
            if rec is not None and u_e.requires_grad:
                u_e.register_hook(lambda g, _e=e: rec(prefix, "up_proj", {_e: g}, gated=False))
            if activation == "relu2":
                act_e = F.relu(u_e).square()
            elif activation == "silu":
                act_e = F.silu(u_e)
            elif activation == "gelu":
                act_e = F.gelu(u_e)
            else:
                raise ValueError(f"unsupported gateless activation: {activation!r}")
        d_e = _apply_stacked_proj(act_e, down_param[e], down_out_first)
        if rec is not None and d_e.requires_grad:
            d_e.register_hook(lambda g, _e=e: rec(prefix, "down_proj", {_e: g}, gated=is_gated))
        out_flat = out_flat.index_add(0, tok_pos, d_e * rw_e)
    return out_flat.reshape(orig_shape)


def compute_mc_fisher_grad_hidden(
    hidden,
    lm_head_fn: Callable,
    n_samples: int = 4,
    chunk_rows: int = 64,
    valid_vocab: int | None = None,
    generator=None,
    lm_head_accum: dict | None = None,
    lm_head_key: str = "lm_head",
):
    """Compute chunked multi-sample empirical Fisher gradient ``dL / d_hidden``.

    Evaluates ``lm_head_fn`` on chunks of at most ``chunk_rows`` tokens, masks padded vocab via
    ``kld_utils.mask_padded_vocab``, draws ``n_samples`` Monte Carlo targets from
    ``softmax(logits)``, and uses the exact ``1 / sqrt(n_samples)`` estimator:

        g_mc = (1 / sqrt(S)) * sum_{s=1..S} d(-log p(y_s | h)) / dh

    which satisfies ``E[g_mc g_mc^T] = F(h)`` while running one backward pass through the trunk.
    When ``lm_head_accum`` is provided, also accumulates ``lm_head`` output-side diagonal Fisher
    ``sum(grad_logits^2)`` under ``lm_head_key`` with zero extra forward/backward pass.
    """
    import torch
    import torch.nn.functional as F

    from . import kld_utils

    ns = _require_pos_int("n_samples", n_samples)
    cr = _require_pos_int("chunk_rows", chunk_rows)
    if hidden.ndim not in (2, 3):
        raise ValueError(f"hidden must be 2-D [T, H] or 3-D [B, T, H], got {tuple(hidden.shape)}")
    orig_shape = hidden.shape
    orig_dtype = hidden.dtype
    h_flat = hidden.reshape(-1, orig_shape[-1])
    n_tok = int(h_flat.shape[0])
    grad_flat = torch.empty((n_tok, orig_shape[-1]), dtype=torch.float32, device=h_flat.device)
    inv_sqrt_s = 1.0 / math.sqrt(float(ns))

    for a in range(0, n_tok, cr):
        b = min(a + cr, n_tok)
        h_chunk = h_flat[a:b].detach().float().requires_grad_(True)
        with torch.enable_grad():
            raw_logits = lm_head_fn(h_chunk.to(orig_dtype)).float()
            logits = kld_utils.mask_padded_vocab(raw_logits, valid_vocab)
            probs = F.softmax(logits, dim=-1)
            probs_det = probs.detach()
            if valid_vocab is not None and int(valid_vocab) < int(probs_det.shape[-1]):
                probs_det = probs_det.clone()
                probs_det[..., int(valid_vocab) :] = 0.0
            row_sums = probs_det.sum(dim=-1, keepdim=True)
            if not torch.isfinite(row_sums).all().item() or (row_sums <= 0).any().item():
                raise ValueError(
                    "non-finite or zero softmax row sum in compute_mc_fisher_grad_hidden"
                )
            probs_det = probs_det / row_sums
            samples = torch.multinomial(
                probs_det, num_samples=ns, replacement=True, generator=generator
            )
            counts = torch.zeros_like(probs_det)
            ones = torch.ones_like(samples, dtype=torch.float32)
            counts.scatter_add_(1, samples, ones)
            # Exact gradient of (1/sqrt(S)) * sum_s (-log p(y_s)) w.r.t. logits
            grad_logits = (float(ns) * probs_det - counts) * inv_sqrt_s
            if valid_vocab is not None and int(valid_vocab) < int(grad_logits.shape[-1]):
                grad_logits[..., int(valid_vocab) :] = 0.0
            if lm_head_accum is not None:
                _accum_diag(
                    lm_head_accum,
                    lm_head_key,
                    (grad_logits.detach().float() ** 2)
                    .reshape(-1, grad_logits.shape[-1])
                    .sum(dim=0),
                )
            (g_h,) = torch.autograd.grad(
                logits,
                h_chunk,
                grad_outputs=grad_logits,
                retain_graph=False,
                create_graph=False,
            )
        if not torch.isfinite(g_h).all().item():
            raise ValueError("non-finite Fisher gradient in compute_mc_fisher_grad_hidden")
        grad_flat[a:b] = g_h.detach().float()
        del h_chunk, raw_logits, logits, probs, probs_det, samples, counts, grad_logits, g_h

    return grad_flat.reshape(orig_shape)


def save_hout_dir(
    hout_diags: dict,
    hout_dir: str | Path,
    *,
    n_rows: int = 0,
    n_samples: int = 4,
    micro_batch_rows: int = 8,
    mem_estimate: dict | None = None,
    extra_meta: dict | None = None,
) -> dict:
    """Save per-key 1-D FP32 ``hout_diag`` safetensors files (strictly NO ``"hin"`` keys)."""
    import torch

    out_path = Path(hout_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    keys = sorted(hout_diags.keys())
    if not keys:
        raise ValueError("hout_diags is empty; nothing to save")
    for key in keys:
        clean_key = _validate_diag_key(key)
        diag = hout_diags[key].detach().to(dtype=torch.float32, device="cpu").contiguous()
        if diag.ndim != 1 or diag.numel() == 0:
            raise ValueError(
                f"{clean_key}: hout_diag must be non-empty 1-D FP32, got {tuple(diag.shape)}"
            )
        if not torch.isfinite(diag).all().item():
            raise ValueError(f"{clean_key}: non-finite values in hout_diag")
        if (diag < 0).any().item():
            raise ValueError(f"{clean_key}: negative values in hout_diag")
        atomic_save_file({"hout_diag": diag}, out_path / f"{clean_key}.safetensors")

    manifest = {
        "schema": HOUT_SCHEMA,
        "n_keys": len(keys),
        "keys": keys,
        "n_rows": int(n_rows),
        "n_samples": int(n_samples),
        "micro_batch_rows": int(micro_batch_rows),
        "mem_estimate": mem_estimate,
    }
    if extra_meta is not None:
        manifest["extra"] = extra_meta
    atomic_write_text(out_path / "manifest.json", json.dumps(manifest, indent=1))
    return manifest


def validate_hout_dir(
    hout_dir: str | Path,
    *,
    required_keys: list[str] | set[str] | tuple[str, ...] | None = None,
) -> dict:
    """Verify ``hout_dir`` matches ExLlamaV3 ``hout_diag`` disk schema with ZERO ``"hin"`` keys."""
    import torch
    from safetensors import safe_open

    d = Path(hout_dir)
    if not d.is_dir():
        raise ValueError(f"hout_dir does not exist or is not a directory: {d}")
    files = sorted(d.glob("*.safetensors"))
    if not files:
        raise ValueError(f"hout_dir contains no .safetensors files: {d}")

    total_elements = 0
    zero_keys: list[str] = []
    present_keys: set[str] = set()
    for f in files:
        present_keys.add(f.stem)
        with safe_open(str(f), framework="pt", device="cpu") as sf:
            t_keys = list(sf.keys())
            if "hin" in t_keys:
                raise ValueError(
                    f"{f.name}: forbidden 'hin' key found in hout_dir; ExLlamaV3 "
                    "convert_model enters precomputed state=None mode when 'hin' files exist"
                )
            if "hout_diag" not in t_keys:
                raise ValueError(
                    f"{f.name}: missing required 'hout_diag' key (found {sorted(t_keys)})"
                )
            if set(t_keys) != {"hout_diag"}:
                raise ValueError(f"{f.name}: expected ONLY 'hout_diag' key, found {sorted(t_keys)}")
            t = sf.get_tensor("hout_diag")
        if t.dtype != torch.float32:
            raise ValueError(f"{f.name}: expected float32 hout_diag, got {t.dtype}")
        if t.ndim != 1:
            raise ValueError(f"{f.name}: expected 1-D hout_diag, got shape {tuple(t.shape)}")
        if t.numel() == 0:
            raise ValueError(f"{f.name}: empty hout_diag tensor")
        if not torch.isfinite(t).all().item():
            raise ValueError(f"{f.name}: non-finite values in hout_diag")
        if (t < 0).any().item():
            raise ValueError(f"{f.name}: negative values in hout_diag")
        total_elements += int(t.numel())
        if float(t.abs().sum().item()) == 0.0:
            zero_keys.append(f.stem)

    if required_keys is not None:
        req = {str(k) for k in required_keys}
        missing = sorted(req - present_keys)
        if missing:
            raise ValueError(
                f"hout_dir missing {len(missing)}/{len(req)} required key(s), e.g. {missing[:5]}"
            )

    return {
        "hout_dir": str(d),
        "schema": HOUT_SCHEMA,
        "n_files": len(files),
        "total_elements": total_elements,
        "zero_keys": zero_keys,
        "has_hin": False,
        "ok": True,
    }


def _is_stacked_experts_module(mod) -> bool:
    import torch

    down = getattr(mod, "down_proj", None)
    if not isinstance(down, torch.Tensor) or down.ndim != 3:
        return False
    gu = getattr(mod, "gate_up_proj", None)
    up = getattr(mod, "up_proj", None)
    return (isinstance(gu, torch.Tensor) and gu.ndim == 3) or (
        isinstance(up, torch.Tensor) and up.ndim == 3
    )


def _stacked_expert_mlp_prefix(layer_prefix: str, sub_name: str) -> str:
    full = f"{layer_prefix}.{sub_name}" if sub_name else layer_prefix
    if full.endswith(".experts"):
        return full[: -len(".experts")]
    return full


def capture_hout_diag_from_layers(
    layers: list,
    inputs: list,
    lm_head_fn: Callable,
    hout_dir: str | Path,
    *,
    layer_prefixes: list[str] | None = None,
    micro_batch_rows: int = 8,
    n_samples: int = 4,
    lm_head_chunk_rows: int = 64,
    valid_vocab: int | None = None,
    device: str = "cpu",
    unload_fn: Callable | None = None,
    load_fn: Callable | None = None,
    layer_forward_fn: Callable | None = None,
    generator=None,
    mem_estimate: dict | None = None,
    capture_lm_head: bool = True,
    lm_head_key: str = "lm_head",
    row_context_fn: Callable[[int], None] | None = None,
) -> dict:
    """Capture ``hout_diag`` layer-by-layer with 1-row GPU execution and zero ``dW`` allocation."""
    import torch
    import torch.nn as nn

    if not layers:
        raise ValueError("layers must be non-empty")
    if not inputs:
        raise ValueError("inputs must be non-empty")
    mb = _require_pos_int("micro_batch_rows", micro_batch_rows)
    ns = _require_pos_int("n_samples", n_samples)
    cr = _require_pos_int("lm_head_chunk_rows", lm_head_chunk_rows)
    if layer_prefixes is not None and len(layer_prefixes) != len(layers):
        raise ValueError(
            f"layer_prefixes length ({len(layer_prefixes)}) != layers length ({len(layers)})"
        )

    for layer in layers:
        for p in layer.parameters():
            p.requires_grad_(False)

    accum: dict[str, torch.Tensor] = {}
    n_layers = len(layers)
    n_rows = len(inputs)

    def _expert_recorder(prefix: str, role: str, grad_map, *, gated: bool = True) -> None:
        unroll_stacked_expert_hout(prefix, {role: grad_map}, accum, gated=gated)

    for mb_start in range(0, n_rows, mb):
        batch_rows = inputs[mb_start : mb_start + mb]
        m = len(batch_rows)
        boundaries: list[list[torch.Tensor | None]] = [[None] * m for _ in range(n_layers)]
        cur_rows = [r.detach().cpu() for r in batch_rows]

        # 1. Forward micro-batch, 1 row at a time per layer, storing detached CPU boundaries.
        for l_idx, layer in enumerate(layers):
            if load_fn is not None:
                load_fn(l_idx, layer, device)
            try:
                for p in layer.parameters():
                    p.requires_grad_(False)
                with torch.no_grad():
                    for r in range(m):
                        if row_context_fn is not None:
                            row_context_fn(mb_start + r)
                        boundaries[l_idx][r] = cur_rows[r]
                        x_dev = cur_rows[r].to(device)
                        y_dev = (
                            layer_forward_fn(l_idx, layer, x_dev)
                            if layer_forward_fn is not None
                            else layer(x_dev)
                        )
                        cur_rows[r] = y_dev.detach().cpu()
                        del x_dev, y_dev
            finally:
                if unload_fn is not None:
                    unload_fn(l_idx, layer)

        # 2. Chunked multi-sample empirical Fisher gradient at lm_head (1 row at a time).
        grad_rows: list[torch.Tensor] = []
        for r in range(m):
            if row_context_fn is not None:
                row_context_fn(mb_start + r)
            h_dev = cur_rows[r].to(device)
            g_dev = compute_mc_fisher_grad_hidden(
                h_dev,
                lm_head_fn,
                n_samples=ns,
                chunk_rows=cr,
                valid_vocab=valid_vocab,
                generator=generator,
                lm_head_accum=accum if capture_lm_head else None,
                lm_head_key=lm_head_key,
            )
            grad_rows.append(g_dev.detach().cpu())
            del h_dev, g_dev
        del cur_rows

        # 3. Reverse backward pass, 1 row at a time, with frozen weights (ZERO dW buffers!).
        for l_idx in range(n_layers - 1, -1, -1):
            layer = layers[l_idx]
            prefix = (
                layer_prefixes[l_idx]
                if layer_prefixes is not None
                else f"model.language_model.layers.{l_idx}"
            )
            if load_fn is not None:
                load_fn(l_idx, layer, device)
            handles = []
            patched_experts: list[tuple[object, Callable]] = []
            try:
                for p in layer.parameters():
                    p.requires_grad_(False)

                for sub_name, sub_mod in layer.named_modules():
                    if isinstance(sub_mod, nn.Linear):
                        lin_key = f"{prefix}.{sub_name}" if sub_name else prefix

                        def _make_hook(_k: str):
                            def _hook(_mod, _inp, out):
                                if out is None or not isinstance(out, torch.Tensor):
                                    return None
                                if not out.is_floating_point():
                                    return None
                                # For input-id-driven frozen projections (e.g. PLE key_proj/value_proj),
                                # `out.requires_grad` starts False because neither input nor weight requires
                                # grad; enabling grad on the output activation captures exact dL/d(out)
                                # without making any weight parameter trainable (0 dW bytes).
                                target_out = out
                                if not target_out.requires_grad:
                                    target_out = target_out.detach().requires_grad_(True)
                                target_out.register_hook(
                                    lambda g, _kk=_k: _accum_diag(
                                        accum,
                                        _kk,
                                        (g.detach().float() ** 2)
                                        .reshape(-1, g.shape[-1])
                                        .sum(dim=0),
                                    )
                                )
                                return target_out if target_out is not out else None

                            return _hook

                        handles.append(sub_mod.register_forward_hook(_make_hook(lin_key)))
                    elif _is_stacked_experts_module(sub_mod):
                        mlp_pfx = _stacked_expert_mlp_prefix(prefix, sub_name)
                        orig_fwd = sub_mod.forward
                        has_gu = (
                            getattr(sub_mod, "gate_up_proj", None) is not None
                            and sub_mod.gate_up_proj.ndim == 3
                        )
                        proj_p = sub_mod.gate_up_proj if has_gu else sub_mod.up_proj
                        down_p = sub_mod.down_proj
                        n_exp = int(proj_p.shape[0])
                        # Seed zero accumulators so every expert key is guaranteed present even on tiny smoke rows.
                        proj_out_dim = int(proj_p.shape[1]) // (2 if has_gu else 1)
                        down_out_dim = int(down_p.shape[1])
                        for e_idx in range(n_exp):
                            if has_gu:
                                accum.setdefault(
                                    f"{mlp_pfx}.experts.{e_idx}.gate_proj",
                                    torch.zeros(proj_out_dim, dtype=torch.float32),
                                )
                            accum.setdefault(
                                f"{mlp_pfx}.experts.{e_idx}.up_proj",
                                torch.zeros(proj_out_dim, dtype=torch.float32),
                            )
                            accum.setdefault(
                                f"{mlp_pfx}.experts.{e_idx}.down_proj",
                                torch.zeros(down_out_dim, dtype=torch.float32),
                            )

                        def _make_expert_fwd(_m, _pfx: str, _gated: bool):
                            def _wrapped(hidden_states, top_k_index, top_k_weights):
                                return run_stacked_experts_with_hout(
                                    _m,
                                    hidden_states,
                                    top_k_index,
                                    top_k_weights,
                                    prefix=_pfx,
                                    gated=_gated,
                                )

                            return _wrapped

                        sub_mod.forward = _make_expert_fwd(sub_mod, mlp_pfx, has_gu)
                        patched_experts.append((sub_mod, orig_fwd))

                with hout_recorder_context(_expert_recorder):
                    for r in range(m):
                        if row_context_fn is not None:
                            row_context_fn(mb_start + r)
                        x_cpu = boundaries[l_idx][r]
                        if x_cpu is None or not x_cpu.is_floating_point():
                            raise ValueError(
                                f"layer {l_idx} row {r}: boundary tensor must be floating-point"
                            )
                        x_dev = x_cpu.to(device).detach().requires_grad_(True)
                        with torch.enable_grad():
                            y_dev = (
                                layer_forward_fn(l_idx, layer, x_dev)
                                if layer_forward_fn is not None
                                else layer(x_dev)
                            )
                        if not y_dev.requires_grad:
                            raise RuntimeError(
                                f"layer {l_idx} output does not require grad with x.requires_grad=True"
                            )
                        g_out_dev = grad_rows[r].to(device=y_dev.device, dtype=y_dev.dtype)
                        y_dev.backward(g_out_dev)
                        if x_dev.grad is None:
                            raise RuntimeError(f"layer {l_idx} backward produced no input grad")
                        grad_rows[r] = x_dev.grad.detach().cpu()
                        del x_dev, y_dev, g_out_dev

                for name, p in layer.named_parameters():
                    if p.requires_grad or p.grad is not None:
                        raise RuntimeError(
                            f"layer {l_idx} param {name!r} allocated grad or turned trainable"
                        )
            finally:
                for sub_mod, orig_fwd in patched_experts:
                    sub_mod.forward = orig_fwd
                for h in handles:
                    h.remove()
                boundaries[l_idx] = [None] * m
                if unload_fn is not None:
                    unload_fn(l_idx, layer)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        del grad_rows, boundaries

    scale = 1.0 / float(n_rows)
    averaged = {k: (v * scale).contiguous() for k, v in accum.items()}
    manifest = save_hout_dir(
        averaged,
        hout_dir,
        n_rows=n_rows,
        n_samples=ns,
        micro_batch_rows=mb,
        mem_estimate=mem_estimate,
    )
    validation = validate_hout_dir(hout_dir, required_keys=list(averaged.keys()))
    manifest["validation"] = validation
    return manifest


def _load_cal_token_rows(cal_data: str | Path, *, seq_len: int) -> list:
    """Load non-empty 1-D integer calibration token rows (CPU) sliced to ``seq_len``."""
    import torch

    sl = _require_pos_int("seq_len", seq_len)
    path = Path(cal_data)
    if not path.is_file():
        raise FileNotFoundError(f"cal_data file not found: {path}")

    suffix = path.suffix.lower()
    ids = None
    lengths = None
    if suffix == ".safetensors":
        from safetensors import safe_open

        with safe_open(str(path), framework="pt", device="cpu") as sf:
            keys = list(sf.keys())
            if "input_ids" in keys:
                ids = sf.get_tensor("input_ids")
            else:
                for k in keys:
                    if k == "lengths":
                        continue
                    cand = sf.get_tensor(k)
                    if cand.ndim == 2:
                        ids = cand
                        break
            if "lengths" in keys:
                lengths = sf.get_tensor("lengths")
        if ids is None:
            raise ValueError(f"{path}: no 'input_ids' or 2-D tensor found in safetensors file")
    elif suffix == ".pt":
        payload = torch.load(str(path), map_location="cpu", weights_only=True)
        if isinstance(payload, dict):
            ids = payload.get("input_ids")
            if ids is None:
                raise ValueError(f"{path}: dict payload missing required 'input_ids' tensor")
            lengths = payload.get("seg_lens") if "seg_lens" in payload else payload.get("lengths")
        elif isinstance(payload, torch.Tensor):
            ids = payload
        else:
            raise TypeError(f"{path}: unsupported .pt payload type {type(payload).__name__}")
    else:
        raise ValueError(
            f"unsupported cal_data format {path.suffix!r}; expected .safetensors or .pt"
        )

    if not isinstance(ids, torch.Tensor) or ids.ndim != 2:
        shape = tuple(ids.shape) if isinstance(ids, torch.Tensor) else type(ids).__name__
        raise ValueError(f"{path}: expected 2-D input_ids tensor, got {shape}")
    int_dtypes = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
    if ids.dtype not in int_dtypes:
        raise ValueError(f"{path}: expected integer input_ids dtype, got {ids.dtype}")
    if ids.shape[0] == 0 or ids.shape[1] == 0:
        raise ValueError(f"{path}: input_ids tensor is empty with shape {tuple(ids.shape)}")

    ids_cpu = ids.to(dtype=torch.long, device="cpu")
    n_rows, max_cols = int(ids_cpu.shape[0]), int(ids_cpu.shape[1])

    lens_cpu = None
    if lengths is not None:
        if not isinstance(lengths, torch.Tensor) or lengths.ndim != 1:
            raise ValueError(f"{path}: lengths must be a 1-D tensor")
        if lengths.dtype not in int_dtypes:
            raise ValueError(f"{path}: expected integer lengths dtype, got {lengths.dtype}")
        if int(lengths.shape[0]) != n_rows:
            raise ValueError(
                f"{path}: lengths count ({int(lengths.shape[0])}) != input_ids rows ({n_rows})"
            )
        lens_cpu = lengths.to(dtype=torch.long, device="cpu")

    rows: list[torch.Tensor] = []
    for i in range(n_rows):
        raw_len = int(lens_cpu[i].item()) if lens_cpu is not None else max_cols
        if raw_len <= 0:
            raise ValueError(f"{path}: row {i} has non-positive length {raw_len}")
        row_len = min(raw_len, max_cols, sl)
        rows.append(ids_cpu[i, :row_len].contiguous())
    return rows


class _TiedLMHead:
    """Thin callable wrapper for tied ``embed_tokens.weight`` when ``lm_head`` is absent."""

    def __init__(self, embed_mod) -> None:
        self.embed_mod = embed_mod

    @property
    def weight(self):
        return self.embed_mod.weight

    def to(self, *args, **kwargs):
        self.embed_mod.to(*args, **kwargs)
        return self

    def __call__(self, x):
        import torch.nn.functional as F

        return F.linear(x, self.embed_mod.weight)


def _find_first_attr(candidates: tuple, names: tuple[str, ...]):
    for obj in candidates:
        if obj is None:
            continue
        for name in names:
            val = getattr(obj, name, None)
            if val is not None:
                return val
    return None


def _resolve_hf_model_parts(model):
    """Locate ``(embed_tokens, layers, final_norm, lm_head, layer_prefixes)`` on an HF model."""
    m_inner = getattr(model, "model", None)
    m_vlm_lm = getattr(m_inner, "language_model", None) if m_inner is not None else None
    m_top_lm = getattr(model, "language_model", None)
    m_top_lm_bb = getattr(m_top_lm, "backbone", None) if m_top_lm is not None else None
    m_backbone = getattr(model, "backbone", None)

    layers = None
    prefix_tmpl = None
    base = None
    outer = None

    if m_vlm_lm is not None and getattr(m_vlm_lm, "layers", None) is not None:
        layers = m_vlm_lm.layers
        prefix_tmpl = "model.language_model.layers.{i}"
        base, outer = m_vlm_lm, m_inner
    elif m_inner is not None and getattr(m_inner, "layers", None) is not None:
        layers = m_inner.layers
        prefix_tmpl = (
            "model.language_model.layers.{i}" if m_vlm_lm is not None else "model.layers.{i}"
        )
        base, outer = m_inner, m_inner
    elif m_top_lm_bb is not None and getattr(m_top_lm_bb, "layers", None) is not None:
        layers = m_top_lm_bb.layers
        prefix_tmpl = "language_model.backbone.layers.{i}"
        base, outer = m_top_lm_bb, m_top_lm
    elif m_backbone is not None and getattr(m_backbone, "layers", None) is not None:
        layers = m_backbone.layers
        prefix_tmpl = "backbone.layers.{i}"
        base, outer = m_backbone, m_backbone

    if (
        layers is None
        or prefix_tmpl is None
        or not hasattr(layers, "__len__")
        or not hasattr(layers, "__getitem__")
        or len(layers) == 0
    ):
        raise ValueError(
            "could not locate non-empty decoder layers on HF model "
            "(checked model.model.language_model.layers, model.model.layers, "
            "model.language_model.backbone.layers, model.backbone.layers)"
        )

    search_order = (base, outer, model)
    embed_tokens = _find_first_attr(search_order, ("embed_tokens", "embeddings"))
    if embed_tokens is None:
        raise ValueError("could not locate embed_tokens / embeddings on HF model")

    final_norm = _find_first_attr(search_order, ("norm", "norm_f"))

    lm_head = getattr(model, "lm_head", None)
    if lm_head is None and outer is not None:
        lm_head = getattr(outer, "lm_head", None)
    if lm_head is None:
        if getattr(embed_tokens, "weight", None) is None:
            raise ValueError("could not locate lm_head or tied embed_tokens.weight on HF model")
        lm_head = _TiedLMHead(embed_tokens)

    layer_prefixes = [prefix_tmpl.format(i=i) for i in range(len(layers))]
    return embed_tokens, layers, final_norm, lm_head, layer_prefixes


def _load_local_safetensors_weight_map(hf_dir: Path) -> dict[str, Path] | None:
    """Return ``{tensor_key: safetensors_file_path}`` for a local HF directory, or ``None``."""
    if not hf_dir.is_dir():
        return None
    idx_file = hf_dir / "model.safetensors.index.json"
    if idx_file.is_file():
        raw = json.loads(idx_file.read_text(encoding="utf-8"))
        wmap = raw.get("weight_map")
        if isinstance(wmap, dict) and wmap:
            out: dict[str, Path] = {}
            for k, fname in wmap.items():
                p = hf_dir / str(fname)
                if not p.is_file():
                    return None
                out[str(k)] = p
            return out
    single = hf_dir / "model.safetensors"
    if single.is_file():
        from safetensors import safe_open

        with safe_open(str(single), framework="pt", device="cpu") as sf:
            return {k: single for k in sf.keys()}
    shards = sorted(hf_dir.glob("*.safetensors"))
    if shards:
        from safetensors import safe_open

        out = {}
        for sh in shards:
            if sh.name == "ngram_embedding.safetensors":
                continue
            with safe_open(str(sh), framework="pt", device="cpu") as sf:
                for k in sf.keys():
                    out[k] = sh
        return out or None
    return None


def _make_disk_sharded_embedding(shards: list[tuple[str, Path, int]], dtype):
    """Build a read-only safetensors-backed ``nn.Module`` embedding (0 GB RAM/VRAM for PLE tables)."""
    import bisect

    import torch
    import torch.nn as nn
    from safetensors import safe_open

    class _DiskShardedEmbedding(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._shards = shards
            self._dtype = dtype
            self._cum_rows: list[int] = []
            total = 0
            for _k, _p, nr in shards:
                total += int(nr)
                self._cum_rows.append(total)
            self.register_buffer(
                "weight",
                torch.empty(
                    (0,), dtype=dtype if dtype is not None else torch.float32, device="cpu"
                ),
                persistent=False,
            )

        def forward(self, indices):
            flat = indices.detach().to(device="cpu", dtype=torch.long).reshape(-1)
            uniq, inv = torch.unique(flat, return_inverse=True)
            uniq_list = uniq.tolist()
            by_shard: dict[int, list[tuple[int, int]]] = {}
            for ui, row_id in enumerate(uniq_list):
                s_idx = bisect.bisect_right(self._cum_rows, row_id)
                if s_idx >= len(self._shards):
                    raise IndexError(
                        f"ngram index {row_id} out of range (total {self._cum_rows[-1]})"
                    )
                base = 0 if s_idx == 0 else self._cum_rows[s_idx - 1]
                by_shard.setdefault(s_idx, []).append((ui, row_id - base))

            uniq_vecs: torch.Tensor | None = None
            for s_idx, pairs in by_shard.items():
                t_key, fpath, _nr = self._shards[s_idx]
                with safe_open(str(fpath), framework="pt", device="cpu") as sf:
                    sl = sf.get_slice(t_key)
                    dim = int(sl.get_shape()[-1])
                    if uniq_vecs is None:
                        uniq_vecs = torch.empty(
                            (len(uniq_list), dim),
                            dtype=self._dtype if self._dtype is not None else torch.float32,
                            device="cpu",
                        )
                    for ui, local_row in pairs:
                        vec = sl[local_row]
                        if vec.is_floating_point() and self._dtype is not None:
                            vec = vec.to(dtype=self._dtype)
                        uniq_vecs[ui] = vec
            if uniq_vecs is None:
                return torch.empty(
                    (*indices.shape, 0),
                    dtype=self._dtype if self._dtype is not None else torch.float32,
                    device="cpu",
                )
            return uniq_vecs.index_select(0, inv).reshape(*indices.shape, uniq_vecs.shape[-1])

    return _DiskShardedEmbedding()


def _find_sharded_weight_keys(
    base_prefix: str, weight_map: dict[str, Path]
) -> list[tuple[str, Path, int]]:
    from safetensors import safe_open

    pat = re.compile(rf"^{re.escape(base_prefix)}\.shard_(\d+)\.weight$")
    matched: list[tuple[int, str, Path]] = []
    for k, p in weight_map.items():
        m = pat.match(k)
        if m:
            matched.append((int(m.group(1)), k, p))
    if not matched:
        return []
    matched.sort(key=lambda item: item[0])
    out: list[tuple[str, Path, int]] = []
    by_file: dict[Path, list[tuple[int, str]]] = {}
    for idx, (_s, k, p) in enumerate(matched):
        by_file.setdefault(p, []).append((idx, k))
    rows_by_idx: dict[int, int] = {}
    for fpath, entries in by_file.items():
        with safe_open(str(fpath), framework="pt", device="cpu") as sf:
            for idx, k in entries:
                rows_by_idx[idx] = int(sf.get_slice(k).get_shape()[0])
    for idx, (_s, k, p) in enumerate(matched):
        out.append((k, p, rows_by_idx[idx]))
    return out


def _load_stacked_expert_param_from_per_expert_keys(
    full_k: str,
    expected_shape: tuple[int, ...],
    weight_map: dict[str, Path],
    *,
    device: str,
    dtype,
):
    """Assemble a 3-D stacked expert param from per-expert 2-D ``.{e}.{gate,up,down}_proj.weight`` keys."""
    import torch
    from safetensors import safe_open

    if len(expected_shape) != 3:
        return None
    n_exp = int(expected_shape[0])
    if full_k.endswith(".gate_up_proj"):
        stem = full_k[: -len(".gate_up_proj")]
        g_keys = [f"{stem}.{e}.gate_proj.weight" for e in range(n_exp)]
        u_keys = [f"{stem}.{e}.up_proj.weight" for e in range(n_exp)]
        if not all(k in weight_map for k in g_keys) or not all(k in weight_map for k in u_keys):
            return None
        by_file: dict[Path, list[tuple[int, str, str]]] = {}
        for e in range(n_exp):
            by_file.setdefault(weight_map[g_keys[e]], []).append((e, "g", g_keys[e]))
            by_file.setdefault(weight_map[u_keys[e]], []).append((e, "u", u_keys[e]))
        gates: list[torch.Tensor | None] = [None] * n_exp
        ups: list[torch.Tensor | None] = [None] * n_exp
        for fpath, entries in by_file.items():
            with safe_open(str(fpath), framework="pt", device="cpu") as sf:
                for e, kind, k in entries:
                    t = sf.get_tensor(k)
                    if t.is_floating_point() and dtype is not None and t.dtype != torch.float32:
                        t = t.to(dtype=dtype)
                    if kind == "g":
                        gates[e] = t
                    else:
                        ups[e] = t
        stacked = torch.stack([torch.cat([gates[e], ups[e]], dim=0) for e in range(n_exp)], dim=0)
        return stacked.to(device=device)

    for suffix in (".down_proj", ".up_proj"):
        if full_k.endswith(suffix):
            stem = full_k[: -len(suffix)]
            role = suffix[1:]
            keys = [f"{stem}.{e}.{role}.weight" for e in range(n_exp)]
            if not all(k in weight_map for k in keys):
                return None
            by_file_s: dict[Path, list[tuple[int, str]]] = {}
            for e in range(n_exp):
                by_file_s.setdefault(weight_map[keys[e]], []).append((e, keys[e]))
            parts: list[torch.Tensor | None] = [None] * n_exp
            for fpath, entries in by_file_s.items():
                with safe_open(str(fpath), framework="pt", device="cpu") as sf:
                    for e, k in entries:
                        t = sf.get_tensor(k)
                        if t.is_floating_point() and dtype is not None and t.dtype != torch.float32:
                            t = t.to(dtype=dtype)
                        parts[e] = t
            return torch.stack(parts, dim=0).to(device=device)
    return None


def _materialize_module_from_safetensors(
    mod,
    mod_prefix: str,
    weight_map: dict[str, Path],
    *,
    device: str,
    dtype,
) -> int:
    """Stream parameters/buffers of a meta-initialized submodule directly from safetensors."""
    import torch
    from safetensors import safe_open

    by_file: dict[Path, list[tuple[str, str, bool]]] = {}
    sharded_embeddings: list[tuple[str, list[tuple[str, Path, int]]]] = []
    stacked_experts_to_assemble: list[tuple[str, str, tuple[int, ...]]] = []
    for pname, p in mod.named_parameters():
        full_k = f"{mod_prefix}.{pname}" if mod_prefix else pname
        fpath = weight_map.get(full_k)
        if fpath is not None:
            by_file.setdefault(fpath, []).append((pname, full_k, True))
        elif pname.endswith(".weight"):
            stem = full_k[: -len(".weight")]
            shards = _find_sharded_weight_keys(stem, weight_map)
            if shards:
                sharded_embeddings.append((pname[: -len(".weight")], shards))
        elif p.ndim == 3 and pname.endswith((".gate_up_proj", ".up_proj", ".down_proj")):
            stacked_experts_to_assemble.append((pname, full_k, tuple(int(d) for d in p.shape)))
    for bname, _b in mod.named_buffers():
        full_k = f"{mod_prefix}.{bname}" if mod_prefix else bname
        fpath = weight_map.get(full_k)
        if fpath is not None:
            by_file.setdefault(fpath, []).append((bname, full_k, False))

    loaded = 0
    for fpath, entries in by_file.items():
        with safe_open(str(fpath), framework="pt", device="cpu") as sf:
            for rel_name, full_k, is_param in entries:
                t = sf.get_tensor(full_k)
                if t.is_floating_point() and dtype is not None:
                    # Keep FP32 state/norm weights in FP32 when source is FP32, cast BF16/FP16 to dtype.
                    if t.dtype != torch.float32:
                        t = t.to(dtype=dtype)
                # Keep giant frozen n-gram tables on CPU so 41 GB PLE tables never touch GPU VRAM.
                target_dev = "cpu" if "ngram_embedding" in rel_name else device
                t = t.to(device=target_dev)
                parts = rel_name.split(".")
                parent = mod
                for part in parts[:-1]:
                    parent = getattr(parent, part)
                leaf = parts[-1]
                if is_param:
                    parent._parameters[leaf] = torch.nn.Parameter(t, requires_grad=False)
                else:
                    parent._buffers[leaf] = t
                loaded += 1

    # Assemble 3-D stacked expert weights from per-expert 2-D safetensors keys (HF Qwen4/Qwen3.5 format).
    for rel_name, full_k, shp in stacked_experts_to_assemble:
        assembled = _load_stacked_expert_param_from_per_expert_keys(
            full_k, shp, weight_map, device=device, dtype=dtype
        )
        if assembled is not None:
            parts = rel_name.split(".")
            parent = mod
            for part in parts[:-1]:
                parent = getattr(parent, part)
            parent._parameters[parts[-1]] = torch.nn.Parameter(assembled, requires_grad=False)
            loaded += int(shp[0])

    # Attach disk-sharded read-only embedding proxy for sharded PLE n-gram tables.
    for sub_path, shards in sharded_embeddings:
        parts = sub_path.split(".")
        parent = mod
        for part in parts[:-1]:
            parent = getattr(parent, part)
        setattr(parent, parts[-1], _make_disk_sharded_embedding(shards, dtype=dtype))
        loaded += len(shards)

    # Materialize any remaining non-persistent buffers still on meta
    for bname, b in list(mod.named_buffers()):
        if b is not None and b.device.type == "meta":
            parts = bname.split(".")
            parent = mod
            for part in parts[:-1]:
                parent = getattr(parent, part)
            parent._buffers[parts[-1]] = torch.zeros(b.shape, dtype=b.dtype, device=device)
    return loaded


def _release_module_to_meta(mod) -> None:
    import torch

    for pname, p in list(mod.named_parameters()):
        if p is not None and p.device.type != "meta":
            parts = pname.split(".")
            parent = mod
            for part in parts[:-1]:
                parent = getattr(parent, part)
            parent._parameters[parts[-1]] = torch.nn.Parameter(
                torch.empty(p.shape, dtype=p.dtype, device="meta"), requires_grad=False
            )


def _is_vlm_config_dict(cfg_dict: dict | None) -> bool:
    if not isinstance(cfg_dict, dict):
        return False
    archs = cfg_dict.get("architectures") or []
    if any(isinstance(a, str) and "ConditionalGeneration" in a for a in archs):
        return True
    mt = str(cfg_dict.get("model_type") or "").lower()
    return mt in ("qwen3_5", "qwen4_moe", "qwen4_exp") and isinstance(
        cfg_dict.get("text_config"), dict
    )


def _build_hf_model_for_capture(
    hf_dir: str | Path,
    *,
    dtype,
    trust_remote_code: bool,
) -> tuple[object, dict[str, Path] | None]:
    """Load HF model for capture, preferring meta-init + safetensors streaming when local."""
    import torch
    from transformers import AutoModelForCausalLM

    hf_path = Path(hf_dir)
    raw_cfg: dict | None = None
    cfg_file = hf_path / "config.json"
    if cfg_file.is_file():
        raw_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        mt = str(raw_cfg.get("model_type") or "")
        if mt == "qwen4_moe" and not trust_remote_code:
            try:
                import transformers
                from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES

                if mt not in CONFIG_MAPPING_NAMES:
                    raise RuntimeError(
                        f"Installed transformers=={transformers.__version__} does not register "
                        "model_type='qwen4_moe'. Upgrade to transformers>=5.26.0 (or a compatible "
                        "build registering qwen4_moe) before running hout_diag --capture on "
                        "Qwen4-35B-A3B."
                    )
            except ImportError:
                pass

    prefer_vlm = _is_vlm_config_dict(raw_cfg)
    weight_map = _load_local_safetensors_weight_map(hf_path)

    # Prefer 1-layer-at-a-time streaming on meta device for local safetensors checkpoints
    # so 55-114 GB BF16 models never materialize full weights in host RAM.
    if weight_map is not None and cfg_file.is_file():
        try:
            from transformers import AutoConfig, AutoModelForImageTextToText
        except ImportError:
            AutoConfig = None  # type: ignore[assignment]
            AutoModelForImageTextToText = None  # type: ignore[assignment]
        if AutoConfig is not None:
            cfg = AutoConfig.from_pretrained(  # nosec B615
                str(hf_dir), trust_remote_code=bool(trust_remote_code)
            )
            cls_order = (
                (AutoModelForImageTextToText, AutoModelForCausalLM)
                if (prefer_vlm and AutoModelForImageTextToText is not None)
                else (
                    (AutoModelForCausalLM, AutoModelForImageTextToText)
                    if AutoModelForImageTextToText is not None
                    else (AutoModelForCausalLM,)
                )
            )
            last_err: Exception | None = None
            for auto_cls in cls_order:
                try:
                    with torch.device("meta"):
                        model = auto_cls.from_config(cfg, trust_remote_code=bool(trust_remote_code))
                    return model, weight_map
                except ValueError as exc:
                    last_err = exc
            if last_err is not None:
                raise last_err

    load_kwargs = {
        "dtype": dtype,
        "device_map": "cpu",
        "low_cpu_mem_usage": True,
        "trust_remote_code": bool(trust_remote_code),
    }
    if prefer_vlm:
        from transformers import AutoModelForImageTextToText

        try:
            return (
                AutoModelForImageTextToText.from_pretrained(  # nosec B615
                    str(hf_dir), **load_kwargs
                ),
                None,
            )
        except ValueError:
            return (
                AutoModelForCausalLM.from_pretrained(  # nosec B615
                    str(hf_dir), **load_kwargs
                ),
                None,
            )
    try:
        return (
            AutoModelForCausalLM.from_pretrained(str(hf_dir), **load_kwargs),  # nosec B615
            None,
        )
    except ValueError:
        from transformers import AutoModelForImageTextToText

        return (
            AutoModelForImageTextToText.from_pretrained(  # nosec B615
                str(hf_dir), **load_kwargs
            ),
            None,
        )


def _compute_causal_mask_4d(seq_len: int, device, dtype):
    import torch

    mask = torch.zeros((1, 1, seq_len, seq_len), dtype=dtype, device=device)
    if seq_len > 1:
        upper = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=device), diagonal=1
        )
        mask = mask.masked_fill(upper.unsqueeze(0).unsqueeze(0), torch.finfo(dtype).min)
    return mask


def _compute_position_embeddings(rotary_emb, x_sample, seq_len: int, device, dtype):
    import torch

    # Detect 3-D MRoPE (Qwen3.5 / Qwen4) vs standard 2-D RoPE
    pos_2d = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)
    pos_3d = pos_2d.unsqueeze(0).expand(3, -1, -1)
    with torch.no_grad():
        try:
            pos_emb = rotary_emb(x_sample, pos_3d)
            return pos_emb, pos_3d
        except (RuntimeError, ValueError, IndexError):
            pos_emb = rotary_emb(x_sample, pos_2d)
            return pos_emb, pos_2d


def capture_hout_diag_from_hf(
    hf_dir: str | Path,
    cal_data: str | Path,
    out_dir: str | Path,
    *,
    micro_batch_rows: int = 8,
    seq_len: int = 2048,
    n_samples: int = 4,
    lm_head_chunk_rows: int = 64,
    device: str = "cuda:0",
    trust_remote_code: bool = False,
    valid_vocab: int | None = None,
    model_loader: Callable | None = None,
    max_rows: int | None = None,
    seed: int = 1234,
) -> dict:
    """Capture ``hout_diag`` directly from an HF causal LM/VLM checkpoint and calibration file."""
    import torch

    mb = _require_pos_int("micro_batch_rows", micro_batch_rows)
    sl = _require_pos_int("seq_len", seq_len)
    ns = _require_pos_int("n_samples", n_samples)
    cr = _require_pos_int("lm_head_chunk_rows", lm_head_chunk_rows)
    if max_rows is not None:
        max_rows = _require_pos_int("max_rows", max_rows)
    if valid_vocab is not None:
        valid_vocab = _require_pos_int("valid_vocab", valid_vocab)

    token_rows = _load_cal_token_rows(cal_data, seq_len=sl)
    if max_rows is not None:
        token_rows = token_rows[:max_rows]
    if not token_rows:
        raise ValueError(f"{cal_data}: no calibration token rows remain after max_rows={max_rows}")

    dev_str = str(device)
    is_cpu = dev_str == "cpu"
    dtype = torch.bfloat16 if dev_str.startswith("cuda") else torch.float32

    weight_map: dict[str, Path] | None = None
    if model_loader is not None:
        model = model_loader(hf_dir, trust_remote_code=bool(trust_remote_code))
    else:
        model, weight_map = _build_hf_model_for_capture(
            hf_dir, dtype=dtype, trust_remote_code=bool(trust_remote_code)
        )

    from . import fp32_state

    fp32_state.patch_hf_gdn_fp32(model)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    embed, layers, final_norm, lm_head, layer_prefixes = _resolve_hf_model_parts(model)
    layer_list = list(layers)
    search_bases = (
        getattr(getattr(model, "model", None), "language_model", None),
        getattr(model, "model", None),
        getattr(getattr(model, "language_model", None), "backbone", None),
        getattr(model, "language_model", None),
        getattr(model, "backbone", None),
        model,
    )
    rotary_emb = _find_first_attr(search_bases, ("rotary_emb",))
    hyper_mixer = _find_first_attr(search_bases, ("hyper_connection_mixer",))
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg)
    hc_count = int(getattr(text_cfg, "hc_count", 1) or 1)

    # Derive prefix of base model for streaming non-layer components (embed_tokens, norm, mixer, lm_head)
    base_prefix = (
        layer_prefixes[0].rsplit(".layers.", 1)[0] if ".layers." in layer_prefixes[0] else ""
    )
    if weight_map is not None:
        embed_pfx = f"{base_prefix}.embed_tokens" if base_prefix else "embed_tokens"
        if f"{embed_pfx}.weight" not in weight_map:
            for cand_k in weight_map:
                if cand_k.endswith("embed_tokens.weight") or cand_k.endswith("embeddings.weight"):
                    embed_pfx = cand_k.rsplit(".", 1)[0]
                    break
        _materialize_module_from_safetensors(
            embed, embed_pfx, weight_map, device="cpu", dtype=dtype
        )
        if rotary_emb is not None and any(b.device.type == "meta" for b in rotary_emb.buffers()):
            # Re-instantiate rotary_emb on CPU so inv_freq buffers have exact trigonometric values.
            rotary_emb = type(rotary_emb)(config=text_cfg)

    with torch.no_grad():
        inputs = []
        for row in token_rows:
            h_emb = embed(row.unsqueeze(0)).detach().cpu()
            if hc_count > 1:
                h_emb = h_emb.repeat(1, 1, hc_count)
            inputs.append(h_emb)
    if weight_map is not None and not isinstance(lm_head, _TiedLMHead):
        _release_module_to_meta(embed)

    head_state = {"on_device": False}
    lm_head_prefix = "lm_head"
    if weight_map is not None and "lm_head.weight" not in weight_map:
        for cand_k in weight_map:
            if cand_k.endswith("lm_head.weight"):
                lm_head_prefix = cand_k.rsplit(".", 1)[0]
                break

    def _ensure_head_on_device() -> None:
        if head_state["on_device"]:
            return
        if weight_map is not None:
            if hyper_mixer is not None:
                _materialize_module_from_safetensors(
                    hyper_mixer,
                    f"{base_prefix}.hyper_connection_mixer"
                    if base_prefix
                    else "hyper_connection_mixer",
                    weight_map,
                    device=dev_str,
                    dtype=dtype,
                )
            if final_norm is not None:
                _materialize_module_from_safetensors(
                    final_norm,
                    f"{base_prefix}.norm" if base_prefix else "norm",
                    weight_map,
                    device=dev_str,
                    dtype=dtype,
                )
            if isinstance(lm_head, _TiedLMHead):
                lm_head.to(dev_str)
            else:
                _materialize_module_from_safetensors(
                    lm_head, lm_head_prefix, weight_map, device=dev_str, dtype=dtype
                )
        elif not is_cpu:
            if hyper_mixer is not None:
                hyper_mixer.to(dev_str)
            if final_norm is not None:
                final_norm.to(dev_str)
            lm_head.to(dev_str)
        head_state["on_device"] = True

    def _offload_head() -> None:
        if not head_state["on_device"]:
            return
        if weight_map is not None:
            if hyper_mixer is not None:
                _release_module_to_meta(hyper_mixer)
            if final_norm is not None:
                _release_module_to_meta(final_norm)
            if isinstance(lm_head, _TiedLMHead):
                if not is_cpu:
                    lm_head.to("cpu")
            else:
                _release_module_to_meta(lm_head)
        elif not is_cpu:
            if hyper_mixer is not None:
                hyper_mixer.to("cpu")
            if final_norm is not None:
                final_norm.to("cpu")
            lm_head.to("cpu")
        head_state["on_device"] = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _load_layer(l_idx: int, layer, dev: str) -> None:
        _offload_head()
        if weight_map is not None:
            _materialize_module_from_safetensors(
                layer, layer_prefixes[l_idx], weight_map, device=str(dev), dtype=dtype
            )
        elif str(dev) != "cpu":
            layer.to(dev)

    def _unload_layer(_l_idx: int, layer) -> None:
        if weight_map is not None:
            _release_module_to_meta(layer)
        elif not is_cpu:
            layer.to("cpu")

    sig_cache: dict[int, set[str]] = {}
    row_state = {"idx": 0}

    def _set_row_context(r_idx: int) -> None:
        row_state["idx"] = int(r_idx)

    def _layer_forward(l_idx: int, layer, x_dev):
        params = sig_cache.get(l_idx)
        if params is None:
            params = set(inspect.signature(layer.forward).parameters.keys())
            sig_cache[l_idx] = params
        kwargs: dict = {}
        seq_t = int(x_dev.shape[1])
        pos_ids = None
        if "position_embeddings" in params and rotary_emb is not None:
            x_ref = (
                x_dev.detach().cpu()[..., : int(getattr(text_cfg, "hidden_size", x_dev.shape[-1]))]
                if hc_count > 1
                else x_dev.detach().cpu()
            )
            pos_emb, pos_ids_cpu = _compute_position_embeddings(
                rotary_emb, x_ref, seq_t, torch.device("cpu"), x_dev.dtype
            )
            if isinstance(pos_emb, (tuple, list)):
                pos_emb = tuple(t.to(device=x_dev.device, dtype=x_dev.dtype) for t in pos_emb)
            kwargs["position_embeddings"] = pos_emb
            pos_ids = pos_ids_cpu.to(device=x_dev.device)
        elif "position_ids" in params:
            pos_ids = torch.arange(seq_t, device=x_dev.device, dtype=torch.long).unsqueeze(0)
        if "position_ids" in params and pos_ids is not None:
            kwargs["position_ids"] = pos_ids
        if "attention_mask" in params:
            layer_type = getattr(layer, "layer_type", None)
            is_linear_layer = layer_type == "linear_attention" or hasattr(layer, "linear_attn")
            # Transformers >=5.26 Qwen4Exp/Qwen4Moe layers expect a cumulative-count compression
            # mask (shape [B, T+1]) from create_compression_mask; 5.24 expects a 4-D causal mask.
            is_qwen4_compressed = (
                layer_type == "indexed_attention"
                or "conv_mask" in params
                or getattr(text_cfg, "model_type", "")
                in ("qwen4_exp", "qwen4_moe", "qwen4_exp_text", "qwen4_moe_text")
            )
            create_comp_mask = None
            if is_qwen4_compressed:
                try:
                    from transformers.masking_utils import create_compression_mask as _ccm

                    create_comp_mask = _ccm
                except ImportError:
                    create_comp_mask = None
            if create_comp_mask is not None:
                kwargs["attention_mask"] = create_comp_mask(
                    config=text_cfg,
                    inputs_embeds=x_dev,
                    attention_mask=None,
                    cache=None,
                )
            elif is_linear_layer:
                kwargs["attention_mask"] = (
                    _compute_causal_mask_4d(seq_t, x_dev.device, x_dev.dtype)
                    if "conv_mask" in params
                    else None
                )
            else:
                kwargs["attention_mask"] = _compute_causal_mask_4d(seq_t, x_dev.device, x_dev.dtype)
        if "conv_mask" in params:
            kwargs["conv_mask"] = None
        if "ple_input_ids" in params:
            cur_toks = token_rows[row_state["idx"]]
            kwargs["ple_input_ids"] = cur_toks.unsqueeze(0).to(
                device=x_dev.device, dtype=torch.long
            )
        if "use_cache" in params:
            kwargs["use_cache"] = False
        out = layer(x_dev, **kwargs)
        if isinstance(out, (tuple, list)):
            out = out[0]
        elif hasattr(out, "last_hidden_state"):
            out = out.last_hidden_state
        if not isinstance(out, torch.Tensor):
            raise TypeError(f"layer {l_idx} returned unexpected output type {type(out).__name__}")
        return out

    def _lm_head_fn(h_chunk):
        _ensure_head_on_device()
        h = hyper_mixer(h_chunk) if hyper_mixer is not None else h_chunk
        h = final_norm(h) if final_norm is not None else h
        return lm_head(h)

    gen_device = dev_str if dev_str.startswith("cuda") else "cpu"
    generator = torch.Generator(device=gen_device).manual_seed(int(seed))

    try:
        return capture_hout_diag_from_layers(
            layer_list,
            inputs,
            _lm_head_fn,
            out_dir,
            layer_prefixes=layer_prefixes,
            micro_batch_rows=mb,
            n_samples=ns,
            lm_head_chunk_rows=cr,
            valid_vocab=valid_vocab,
            device=dev_str,
            unload_fn=_unload_layer,
            load_fn=_load_layer,
            layer_forward_fn=_layer_forward,
            generator=generator,
            capture_lm_head=True,
            lm_head_key="lm_head",
            row_context_fn=_set_row_context,
        )
    finally:
        _offload_head()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="24 GB-safe hout_diag capture & schema validator")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="print JSON memory estimates for 27B/Qwen4/Bolt-74B without GPU or weights",
    )
    ap.add_argument(
        "--capture",
        action="store_true",
        help="capture hout_diag from an HF model and calibration data file",
    )
    ap.add_argument("--hf-dir", default=None, help="path or repo ID of the HF model")
    ap.add_argument("--cal-data", default=None, help="path to calibration .safetensors or .pt")
    ap.add_argument("--out-dir", default=None, help="output directory for hout_diag files")
    ap.add_argument("--micro-batch-rows", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--n-samples", type=int, default=4)
    ap.add_argument("--lm-head-chunk-rows", type=int, default=64)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--trust-remote-code", action="store_true", default=False)
    ap.add_argument("--valid-vocab", type=int, default=None)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--validate", default=None, help="validate an existing hout_dir schema")
    args = ap.parse_args(argv)

    if args.validate:
        report = validate_hout_dir(args.validate)
        print(json.dumps(report, indent=1))
        return 0
    if args.capture:
        missing = [
            flag
            for flag, val in (
                ("--hf-dir", args.hf_dir),
                ("--cal-data", args.cal_data),
                ("--out-dir", args.out_dir),
            )
            if not val
        ]
        if missing:
            ap.error(f"--capture requires {', '.join(missing)}")
        manifest = capture_hout_diag_from_hf(
            args.hf_dir,
            args.cal_data,
            args.out_dir,
            micro_batch_rows=args.micro_batch_rows,
            seq_len=args.seq_len,
            n_samples=args.n_samples,
            lm_head_chunk_rows=args.lm_head_chunk_rows,
            device=args.device,
            trust_remote_code=args.trust_remote_code,
            valid_vocab=args.valid_vocab,
            max_rows=args.max_rows,
            seed=args.seed,
        )
        print(json.dumps(manifest, indent=1))
        return 0
    if args.dry_run:
        estimates = {}
        all_fit = True
        for name, preset in DRY_RUN_PRESETS.items():
            est = estimate_hout_capture_memory(
                seq_len=args.seq_len,
                micro_batch_rows=args.micro_batch_rows,
                **preset,
            )
            estimates[name] = est
            all_fit = all_fit and est["fits_24gb"]
        print(json.dumps(estimates, indent=1))
        return 0 if all_fit else 2
    ap.error("pass --dry-run, --validate <hout_dir>, or --capture ...")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
