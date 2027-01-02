"""Stabilized frozen-trellis OnQ recovery for stock EXL3 hybrid models (L4 24 GB safe).

Trainable (FP32 masters): EXL3 ``svh`` + 2-sided ``suh_mult`` (folded into .suh on export) +
RMSNorm / Qwen3_5RMSNormGated weights.  Frozen: trellis, suh, embeddings (host CPU), GDN/Mamba
scalar state and FP32 recurrent state.

Loss: candidate-wise Dynamic KL with reverse-KL sign fix (alpha_v = sg[p_v/(p_v+q_v)]) over
teacher top-k + tail, chunked lm_head projection (never materialises [T, vocab] logits).

Stabilization (Phase 4 fix for P2 over-sharpening):
  * lr_svh in [2e-4, 3e-4] (default 2.5e-4), lr_norm 2.5e-5
  * linear warmup (warmup_frac default 0.08) + cosine decay
  * grad_clip <= 0.5
  * mid + final checkpoints persisted to trained_params*.pt
  * accept_gate evaluates alpha in {1.0, 0.75, 0.5} (full step -> 0.75 -> 0.5 fallback)
"""

from __future__ import annotations

import argparse
import gc
import glob
import hashlib
import inspect
import json
import math
import os
import random
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors.torch import load_file
except ImportError:  # pragma: no cover - minimal CPU wheel install without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    load_file = None  # type: ignore[assignment]

from . import accept_gate, export_stock, fp32_state
from .atomic_io import atomic_torch_save, atomic_write_text, safe_rmtree
from .kld_utils import mask_padded_vocab

_ModuleBase = nn.Module if nn is not None else object
_AutogradFnBase = torch.autograd.Function if torch is not None else object


def _no_grad(fn):
    return torch.no_grad()(fn) if torch is not None else fn


LOG_ZERO = -1e30


def log(msg: str, prefix: str = "onq") -> None:
    print(f"[{prefix} {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------
# Differentiable unit-svh EXL3 linear (ExLlamaV3 [in, out] layout)
# ---------------------------------------------------------------------------------------------


class DenseUnitLayer:
    """Reference [in, out] layer used in CPU tests."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None = None):
        if weight.dim() != 2:
            raise ValueError(f"DenseUnitLayer requires 2-D weight, got shape {tuple(weight.shape)}")
        self.in_features, self.out_features = weight.shape
        self.weight = weight
        self.bias = bias
        self._cached_weight = None

    def cache_weight(self, enable: bool = True):
        self._cached_weight = self.weight if enable else None

    def forward_unit(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.in_features:
            raise ValueError(f"input last dim {x.shape[-1]} != in_features {self.in_features}")
        return x @ self.weight.to(x.dtype)

    def reconstruct_unit_weight(self) -> torch.Tensor:
        if tuple(self.weight.shape) != (self.in_features, self.out_features):
            raise ValueError(
                f"weight shape {tuple(self.weight.shape)} != {(self.in_features, self.out_features)}"
            )
        return self._cached_weight if self._cached_weight is not None else self.weight


class EXL3UnitLayer:
    """Wrap ExLlamaV3 LinearEXL3 as a unit-svh differentiable layer (bias outside svh)."""

    def __init__(self, inner, config=None):
        from exllamav3.modules.quant.exl3 import LinearEXL3

        self.in_features = inner.in_features
        self.out_features = inner.out_features
        self.bias = inner.bias
        unit_svh = torch.ones_like(inner.svh)
        self._cached_weight = None
        self.unit = LinearEXL3(
            inner.config if config is None else config,
            inner.in_features,
            inner.out_features,
            scale=None,
            su=None,
            sv=None,
            suh=inner.suh,
            svh=unit_svh,
            trellis=inner.trellis,
            mcg=inner.mcg_tensor,
            mul1=inner.mul1_tensor,
            bias=None,
            out_dtype=torch.half,
            key=inner.key,
        )

    @classmethod
    def from_unit_inner(cls, unit, bias=None):
        obj = cls.__new__(cls)
        obj.in_features = unit.in_features
        obj.out_features = unit.out_features
        obj.bias = bias
        obj._cached_weight = None
        obj.unit = unit
        return obj

    def cache_weight(self, enable: bool = True):
        if enable:
            if self._cached_weight is None:
                self._cached_weight = self._reconstruct_uncached()
        else:
            self._cached_weight = None

    def _reconstruct_uncached(self) -> torch.Tensor:
        w = self.unit.get_weight_tensor()
        if tuple(w.shape) != (self.in_features, self.out_features):
            raise ValueError(
                f"EXL3 orientation bug: {tuple(w.shape)} != [in={self.in_features}, out={self.out_features}]"
            )
        return w

    def forward_unit(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.in_features:
            raise ValueError(f"input last dim {x.shape[-1]} != in_features {self.in_features}")
        in_dtype = x.dtype
        xh = x.to(torch.half).contiguous()
        if self._cached_weight is not None:
            y = xh @ self._cached_weight
            return y.to(in_dtype) if in_dtype != torch.half else y
        rows = xh.numel() // self.in_features
        if rows <= 144 or getattr(self.unit.config.infer_params, "no_reconstruct", False):
            y = self.unit.bc.run_alloc(xh, self.out_features, False)
        else:
            y = self.unit.reconstruct_hgemm(xh, torch.half)
        return y.to(in_dtype) if in_dtype != torch.half else y

    def reconstruct_unit_weight(self) -> torch.Tensor:
        if self._cached_weight is not None:
            return self._cached_weight
        return self._reconstruct_uncached()


class EXL3SVHFunction(_AutogradFnBase):
    @staticmethod
    def forward(ctx, x: torch.Tensor, layer, svh: torch.Tensor) -> torch.Tensor:
        y_base = layer.forward_unit(x)
        bias = getattr(layer, "bias", None)
        y = y_base * svh.to(y_base.dtype)
        if bias is not None:
            y = y + bias.to(y.dtype)
        ctx.save_for_backward(y_base, svh)
        ctx.layer = layer
        return y

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        y_base, svh = ctx.saved_tensors
        layer = ctx.layer
        lead = tuple(range(grad_y.ndim - 1))
        grad_svh = (grad_y.float() * y_base.float()).sum(dim=lead)
        if grad_svh.shape != svh.shape:
            grad_svh = grad_svh.reshape(svh.shape)
        grad_x = None
        if ctx.needs_input_grad[0]:
            w = layer.reconstruct_unit_weight()
            if not (
                w.dim() == 2
                and w.shape[0] == layer.in_features
                and w.shape[1] == layer.out_features
            ):
                raise ValueError(
                    f"reconstructed unit weight shape {tuple(w.shape)} != "
                    f"({layer.in_features}, {layer.out_features})"
                )
            gy_s = (grad_y.float() * svh.float()).to(w.dtype)
            gy_2d = gy_s.reshape(-1, gy_s.shape[-1])
            grad_x = (gy_2d @ w.t()).reshape(grad_y.shape[:-1] + (w.shape[0],)).to(grad_y.dtype)
            if getattr(layer, "_cached_weight", None) is not w:
                del w
            del gy_2d
        return grad_x, None, grad_svh.to(svh.dtype)


def exl3_svh_linear(x: torch.Tensor, layer, svh: torch.Tensor) -> torch.Tensor:
    return EXL3SVHFunction.apply(x, layer, svh)


# ---------------------------------------------------------------------------------------------
# Chunked lm_head + Dynamic KL (reverse-KL sign fix)
# ---------------------------------------------------------------------------------------------


def resolve_device_vram_gb(device: str, override: str | float | None = None) -> float:
    """Resolve GPU VRAM budget in GiB from an explicit override or CUDA device query."""
    if override is None or (isinstance(override, str) and override.strip().lower() in ("", "auto")):
        if (
            str(device).strip().lower().startswith("cuda")
            and torch is not None
            and torch.cuda.is_available()
        ):
            try:
                total_bytes = torch.cuda.get_device_properties(device).total_memory
                vram_gib = float(total_bytes) / float(1024**3)
            except (RuntimeError, ValueError, AssertionError, TypeError):
                return 24.0
            return vram_gib if (math.isfinite(vram_gib) and vram_gib > 0.0) else 24.0
        return 24.0
    if isinstance(override, bool):
        raise ValueError(f"device_vram_gb must be a positive number or 'auto', got {override!r}")
    try:
        parsed = float(override)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"device_vram_gb must be a positive number or 'auto', got {override!r}"
        ) from exc
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise ValueError(f"device_vram_gb must be finite and > 0, got {override!r}")
    return parsed


def choose_seq_cap(
    device_vram_gb: float = 24.0,
    peak_estimate_gb: float | None = None,
    requested: int = 4096,
    safe_peak_gb: float = 18.0,
) -> int:
    if device_vram_gb <= 24.5:
        if requested >= 8192 and peak_estimate_gb is not None and peak_estimate_gb <= safe_peak_gb:
            return 8192
        return min(int(requested), 4096)
    return int(requested)


def iter_chunk_logits(
    hidden: torch.Tensor, project_fn: Callable[[torch.Tensor], torch.Tensor], chunk_size: int = 256
):
    if int(chunk_size) <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size!r}")
    t = hidden.shape[0]
    for s in range(0, t, chunk_size):
        e = min(s + chunk_size, t)
        logits = project_fn(hidden[s:e])
        if logits.dim() == 3 and logits.shape[0] == 1:
            logits = logits.squeeze(0)
        yield s, logits.float()


def _cell_loss(p, log_p, q, log_q, eps: float = 1e-9) -> torch.Tensor:
    """Candidate-wise Dynamic KL cell loss: >= 0, reverse-KL safe, zero 1e-9 floor distortion."""
    del eps  # Retained in signature for backward compatibility; use exact tiny floor instead.
    tiny = float(torch.finfo(torch.float32).tiny)
    denom = (p + q).clamp_min(tiny)
    alpha = (p / denom).detach()
    log_tiny = math.log(tiny)
    log_p_safe = torch.where(p > 0, log_p, torch.full_like(log_p, log_tiny))
    log_q_safe = torch.where(q > 0, log_q, torch.full_like(log_q, log_tiny))
    zeros = torch.zeros_like(p)
    term_p = torch.where(p > 0, alpha * p * (log_p_safe - log_q_safe), zeros)
    term_q = torch.where(q > 0, (1.0 - alpha) * q * (log_q_safe - log_p_safe), zeros)
    return term_p + term_q


def dynamic_kl_from_logits(
    logits: torch.Tensor,
    teacher_idx: torch.Tensor,
    teacher_logp: torch.Tensor,
    teacher_tail: torch.Tensor | None = None,
    gen_mask: torch.Tensor | None = None,
    student_topk: int = 0,
    eps: float = 1e-9,
    valid_vocab: int | None = None,
):
    c, v = logits.shape
    dev = logits.device
    tiny = float(torch.finfo(torch.float32).tiny)
    logits = mask_padded_vocab(logits.float(), valid_vocab)
    log_q_full = F.log_softmax(logits, dim=-1)
    t_idx = teacher_idx.to(dev)
    t_logp = teacher_logp.float().to(dev)
    p_t = t_logp.exp()
    if teacher_tail is None:
        p_tail = (1.0 - p_t.sum(dim=1)).clamp_min(0.0)
    else:
        p_tail = teacher_tail.float().to(dev).clamp_min(0.0)
    logq_t = log_q_full.gather(1, t_idx)
    q_t = logq_t.exp()
    v_eff = min(int(v), int(valid_vocab)) if valid_vocab is not None else int(v)
    if student_topk and student_topk > 0:
        k_s = min(int(student_topk), max(v_eff, 1))
        s_logq, s_idx = torch.topk(log_q_full, k=k_s, dim=-1)
        dup = (s_idx.unsqueeze(-1) == t_idx.unsqueeze(1)).any(dim=-1)
        v_rem = max(v_eff - t_idx.shape[1], 1)
        # Unbiased uniform residual per non-teacher token (no 1e-9 distortion clamp).
        p_u = p_tail / float(v_rem)
        n_nondup = (~dup).to(p_tail.dtype).sum(dim=1)
        zeros_s = torch.zeros_like(s_logq)
        p_s = torch.where(dup, zeros_s, p_u.unsqueeze(1).expand_as(s_logq))
        log_p_u = torch.where(
            p_u > 0,
            torch.log(p_u.clamp_min(tiny)),
            torch.full_like(p_u, math.log(tiny)),
        )
        log_p_s = torch.where(dup, zeros_s, log_p_u.unsqueeze(1).expand_as(s_logq))
        q_s = torch.where(dup, zeros_s, s_logq.exp())
        logq_s = torch.where(dup, zeros_s, s_logq)
        p_tail_rem = (p_tail - n_nondup * p_u).clamp_min(0.0)
        p = torch.cat([p_t, p_s], dim=1)
        log_p = torch.cat([t_logp, log_p_s], dim=1)
        q = torch.cat([q_t, q_s], dim=1)
        log_q = torch.cat([logq_t, logq_s], dim=1)
    else:
        p_tail_rem = p_tail
        p, log_p, q, log_q = p_t, t_logp, q_t, logq_t
    q_sum = q.double().sum(dim=1)
    q_tail = (1.0 - q_sum).clamp_min(0.0).to(q.dtype)
    if t_idx.shape[1] >= v_eff:
        p_tail_rem = torch.zeros_like(p_tail_rem)
        q_tail = torch.zeros_like(q_tail)
    else:
        q_tail = torch.where((p_tail_rem == 0) & (q_tail < 1e-5), torch.zeros_like(q_tail), q_tail)
    log_p_tail = torch.where(
        p_tail_rem > 0,
        torch.log(p_tail_rem.clamp_min(tiny)),
        torch.zeros_like(p_tail_rem),
    )
    q_tail_floor = 1e-12
    log_q_tail = torch.where(
        q_tail > q_tail_floor,
        torch.log(q_tail.clamp_min(q_tail_floor)),
        torch.full_like(q_tail, math.log(q_tail_floor)),
    )
    p_all = torch.cat([p, p_tail_rem.unsqueeze(1)], dim=1)
    log_p_all = torch.cat([log_p, log_p_tail.unsqueeze(1)], dim=1)
    q_all = torch.cat([q, q_tail.unsqueeze(1)], dim=1)
    log_q_all = torch.cat([log_q, log_q_tail.unsqueeze(1)], dim=1)
    cells = _cell_loss(p_all, log_p_all, q_all, log_q_all, eps=eps)
    row_loss = cells.sum(dim=1)
    kl = torch.where(p_all > 0, p_all * (log_p_all - log_q_all), torch.zeros_like(p_all)).sum(dim=1)
    mask = (
        torch.ones(c, dtype=torch.bool, device=dev) if gen_mask is None else gen_mask.to(dev).bool()
    )
    return row_loss, kl, mask


def chunked_dynamic_kl_backward(
    hidden,
    project_fn,
    teacher_idx,
    teacher_logp,
    teacher_tail=None,
    gen_mask=None,
    chunk_size=256,
    student_topk=0,
    loss_scale=None,
    do_backward=True,
    eps=1e-9,
    valid_vocab: int | None = None,
) -> dict:
    """Chunked projection + Dynamic KL with backward per chunk (no full [T, V] logits)."""
    if hidden.dim() != 2:
        raise ValueError(f"hidden must be [T, H], got {tuple(hidden.shape)}")
    t = hidden.shape[0]
    total_loss = total_kl = 0.0
    total_count = 0
    row_kls = []
    if gen_mask is None:
        n_mask_total = t
    else:
        n_mask_total = int(gen_mask.bool().sum().item())
    if loss_scale is None:
        loss_scale = 1.0 / max(n_mask_total, 1)
    for s, logits in iter_chunk_logits(hidden, project_fn, chunk_size):
        e = min(s + chunk_size, t)
        tm = None if gen_mask is None else gen_mask[s:e]
        row_loss, row_kl, mask = dynamic_kl_from_logits(
            logits,
            teacher_idx[s:e],
            teacher_logp[s:e],
            None if teacher_tail is None else teacher_tail[s:e],
            gen_mask=tm,
            student_topk=student_topk,
            eps=eps,
            valid_vocab=valid_vocab,
        )
        masked = row_loss * mask.to(row_loss.dtype)
        chunk_sum = masked.sum()
        cnt = int(mask.sum().item())
        total_loss += float(chunk_sum.detach().double().item())
        total_kl += float((row_kl * mask.to(row_kl.dtype)).sum().detach().double().item())
        total_count += cnt
        row_kls.append(row_kl.detach()[mask].cpu())
        if do_backward and chunk_sum.requires_grad:
            (chunk_sum * loss_scale).backward()
        del logits, row_loss, row_kl, masked, chunk_sum
    if total_count == 0:
        raise ValueError("chunked_dynamic_kl_backward scored 0 tokens (empty gen_mask or input)")
    loss_mean = total_loss / total_count
    kl_mean = total_kl / total_count
    if not (math.isfinite(loss_mean) and math.isfinite(kl_mean)):
        raise ValueError(
            f"chunked_dynamic_kl_backward produced non-finite metrics: loss={loss_mean} kl={kl_mean}"
        )
    return {
        "loss_mean": loss_mean,
        "kl_mean": kl_mean,
        "count": total_count,
        "row_kl": torch.cat(row_kls) if row_kls else torch.zeros(0),
        "loss_scale": loss_scale,
    }


class _ChunkedLMHeadKL(_AutogradFnBase):
    @staticmethod
    def forward(
        ctx,
        hidden,
        layer,
        svh,
        suh_mult,
        teacher_idx,
        teacher_logp,
        teacher_tail,
        gen_mask,
        chunk_size,
        student_topk,
        loss_scale,
        need_svh_grad,
        need_suh_grad,
        metrics,
        valid_vocab,
        total_masked_tokens,
    ):
        t = hidden.shape[0]
        total_loss = total_kl = 0.0
        count = 0
        if hasattr(layer, "cache_weight"):
            layer.cache_weight(True)
        try:
            with torch.no_grad():
                h_det = hidden.detach()
                sv = svh.detach()
                sm = suh_mult.detach()
                for s in range(0, t, chunk_size):
                    e = min(s + chunk_size, t)
                    h_scaled = h_det[s:e] * sm.to(h_det.dtype)
                    yb = layer.forward_unit(h_scaled)
                    logits = yb * sv.to(yb.dtype)
                    bias = getattr(layer, "bias", None)
                    if bias is not None:
                        logits = logits + bias.to(logits.dtype)
                    row_loss, row_kl, mask = dynamic_kl_from_logits(
                        logits,
                        teacher_idx[s:e],
                        teacher_logp[s:e],
                        None if teacher_tail is None else teacher_tail[s:e],
                        gen_mask=None if gen_mask is None else gen_mask[s:e],
                        student_topk=student_topk,
                        valid_vocab=valid_vocab,
                    )
                    total_loss += float((row_loss * mask.to(row_loss.dtype)).sum().double().item())
                    total_kl += float((row_kl * mask.to(row_kl.dtype)).sum().double().item())
                    count += int(mask.sum().item())
                    del logits, yb
            if count == 0:
                raise ValueError("_ChunkedLMHeadKL scored 0 tokens (empty gen_mask or input)")
            norm_denom = (
                int(total_masked_tokens)
                if (total_masked_tokens is not None and int(total_masked_tokens) > 0)
                else count
            )
            loss_mean = total_loss / norm_denom
            kl_mean = total_kl / count
            if not (math.isfinite(loss_mean) and math.isfinite(kl_mean)):
                raise ValueError(
                    f"_ChunkedLMHeadKL produced non-finite metrics: loss={loss_mean} kl={kl_mean}"
                )
        except Exception:
            if hasattr(layer, "cache_weight"):
                layer.cache_weight(False)
            raise
        ctx.save_for_backward(
            hidden,
            svh,
            suh_mult,
            teacher_idx,
            teacher_logp,
            teacher_tail if teacher_tail is not None else torch.zeros(0),
            gen_mask if gen_mask is not None else torch.zeros(0, dtype=torch.bool),
        )
        ctx.layer = layer
        ctx.chunk_size = chunk_size
        ctx.student_topk = student_topk
        ctx.loss_scale = loss_scale
        ctx.need_svh_grad = need_svh_grad
        ctx.need_suh_grad = need_suh_grad
        ctx.has_tail = teacher_tail is not None
        ctx.has_mask = gen_mask is not None
        ctx.count = count
        ctx.norm_denom = norm_denom
        ctx.valid_vocab = valid_vocab
        if metrics is not None:
            metrics.update(
                {
                    "loss_mean": total_loss / count,
                    "loss_weighted": loss_mean,
                    "kl_mean": kl_mean,
                    "count": count,
                    "norm_denom": norm_denom,
                }
            )
        return torch.tensor(loss_mean * loss_scale, dtype=torch.float32, device=hidden.device)

    @staticmethod
    def backward(ctx, grad_out):
        hidden, svh, suh_mult, t_idx, t_logp, t_tail, gmask = ctx.saved_tensors
        layer = ctx.layer
        t = hidden.shape[0]
        grad_hidden = torch.zeros_like(hidden)
        grad_svh = torch.zeros_like(svh) if ctx.need_svh_grad else None
        grad_suh = torch.zeros_like(suh_mult) if ctx.need_suh_grad else None
        scale = float(grad_out.item()) * ctx.loss_scale
        if hasattr(layer, "cache_weight") and getattr(layer, "_cached_weight", None) is None:
            layer.cache_weight(True)
        try:
            with torch.enable_grad():
                for s in range(0, t, ctx.chunk_size):
                    e = min(s + ctx.chunk_size, t)
                    h = hidden[s:e].detach().requires_grad_(True)
                    sv = svh.detach().requires_grad_(True) if ctx.need_svh_grad else svh.detach()
                    sm = (
                        suh_mult.detach().requires_grad_(True)
                        if ctx.need_suh_grad
                        else suh_mult.detach()
                    )
                    h_scaled = h * sm.to(h.dtype)
                    logits = EXL3SVHFunction.apply(h_scaled, layer, sv)
                    row_loss, _row_kl, mask = dynamic_kl_from_logits(
                        logits,
                        t_idx[s:e],
                        t_logp[s:e],
                        t_tail[s:e] if ctx.has_tail else None,
                        gen_mask=gmask[s:e] if ctx.has_mask else None,
                        student_topk=ctx.student_topk,
                        valid_vocab=ctx.valid_vocab,
                    )
                    loss = (row_loss * mask.to(row_loss.dtype)).sum() / ctx.norm_denom
                    loss.backward()
                    grad_hidden[s:e] = h.grad
                    if ctx.need_svh_grad:
                        grad_svh += sv.grad
                    if ctx.need_suh_grad:
                        grad_suh += sm.grad
                    del logits, row_loss, h, sv, sm, h_scaled
        finally:
            if hasattr(layer, "cache_weight"):
                layer.cache_weight(False)
        grad_hidden = grad_hidden * scale
        if grad_svh is not None:
            grad_svh = grad_svh * scale
            if ctx.valid_vocab is not None and 0 < int(ctx.valid_vocab) < grad_svh.numel():
                grad_svh[int(ctx.valid_vocab) :] = 0.0
        if grad_suh is not None:
            grad_suh = grad_suh * scale
        return (
            grad_hidden,
            None,
            grad_svh,
            grad_suh,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def chunked_lm_head_dynamic_kl(
    hidden,
    layer,
    svh,
    teacher_idx,
    teacher_logp,
    teacher_tail=None,
    gen_mask=None,
    chunk_size=256,
    student_topk=16,
    loss_scale=1.0,
    metrics=None,
    suh_mult=None,
    valid_vocab: int | None = None,
    total_masked_tokens: int | None = None,
):
    if suh_mult is None:
        suh_mult = torch.ones(layer.in_features, dtype=torch.float32, device=hidden.device)
    return _ChunkedLMHeadKL.apply(
        hidden,
        layer,
        svh,
        suh_mult,
        teacher_idx,
        teacher_logp,
        teacher_tail,
        gen_mask,
        chunk_size,
        student_topk,
        loss_scale,
        bool(svh.requires_grad),
        bool(suh_mult.requires_grad),
        metrics,
        valid_vocab,
        total_masked_tokens,
    )


def kld_summary(kl: torch.Tensor) -> dict:
    kl = kl.float().flatten()
    n = kl.numel()
    if n == 0:
        raise ValueError("kld_summary received 0 KL values")
    if not torch.isfinite(kl).all().item():
        raise ValueError("kld_summary received non-finite KL values")
    s = torch.sort(kl).values

    def q(p):
        idx = min(n - 1, max(0, int(round(p * (n - 1)))))
        return float(s[idx].item())

    return {
        "count": int(n),
        "mean": float(kl.mean().item()),
        "median": float(kl.median().item()),
        "p99": q(0.99),
        "p99_9": q(0.999),
        "max": float(kl.max().item()),
    }


def chunked_kld_eval(
    hidden,
    project_fn,
    teacher_idx,
    teacher_logp,
    teacher_tail=None,
    gen_mask=None,
    chunk_size=256,
    eps=1e-9,
    valid_vocab: int | None = None,
) -> dict:
    t = hidden.shape[0]
    kls = []
    top1_ok = 0
    top1_n = 0
    for s, logits in iter_chunk_logits(hidden, project_fn, chunk_size):
        e = min(s + chunk_size, t)
        tm = None if gen_mask is None else gen_mask[s:e]
        masked_logits = mask_padded_vocab(logits, valid_vocab)
        row_loss, row_kl, mask = dynamic_kl_from_logits(
            masked_logits,
            teacher_idx[s:e],
            teacher_logp[s:e],
            None if teacher_tail is None else teacher_tail[s:e],
            gen_mask=tm,
            student_topk=0,
            eps=eps,
            valid_vocab=valid_vocab,
        )
        pred = masked_logits.argmax(dim=-1)
        agree = (pred == teacher_idx[s:e, 0].to(logits.device)).float()
        if tm is not None:
            agree = agree * tm.float()
        top1_ok += float(agree.sum().item())
        top1_n += int(mask.sum().item())
        kls.append(row_kl[mask].cpu())
    if top1_n == 0:
        raise ValueError("chunked_kld_eval scored 0 tokens (empty gen_mask or input)")
    kl = torch.cat(kls) if kls else torch.zeros(0)
    return {"kl_summary": kld_summary(kl), "top1": top1_ok / top1_n, "count": top1_n}


# ---------------------------------------------------------------------------------------------
# Student modules + builder
# ---------------------------------------------------------------------------------------------


class EXL3LinearModule(_ModuleBase):
    def __init__(self, unit_layer, orig_svh: torch.Tensor, key: str):
        super().__init__()
        self.unit_layer = unit_layer
        self.svh = nn.Parameter(orig_svh.detach().float().clone())
        self.suh_mult = nn.Parameter(torch.ones(unit_layer.in_features, dtype=torch.float32))
        self.key = key

    def forward(self, x):
        x = x * self.suh_mult.to(x.dtype)
        return exl3_svh_linear(x, self.unit_layer, self.svh)


class TrainableRMSNorm(_ModuleBase):
    """Qwen3_5RMSNorm: y = norm(x) * (1 + weight) with FP32 master weight."""

    def __init__(self, eps: float, weight: torch.Tensor):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(weight.detach().float().clone())

    def forward(self, x):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        y = y * (1.0 + self.weight)
        return y.to(x.dtype)


class TrainableRMSNormGated(_ModuleBase):
    """Qwen3_5RMSNormGated with FP32 master weight, full FP32 multiply before output cast."""

    def __init__(self, eps: float, weight: torch.Tensor):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(weight.detach().float().clone())

    def forward(self, hidden_states, gate):
        input_dtype = hidden_states.dtype
        x = hidden_states.float()
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        x = (self.weight.float() * x) * F.silu(gate.float())
        return x.to(input_dtype)


def hf_to_exl3_key(hf_name: str) -> str:
    if hf_name.startswith("model."):
        return "model.language_model." + hf_name[len("model.") :]
    return hf_name


def _replace_module(model: nn.Module, name: str, new_module: nn.Module):
    if "." in name:
        parent_name, attr = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
    else:
        parent, attr = model, name
    setattr(parent, attr, new_module)


def load_text_exl3_tensors(exl3_dir: str) -> dict:
    tensors = {}
    for f in sorted(glob.glob(os.path.join(exl3_dir, "*.safetensors"))):
        d = load_file(f)
        for k, v in d.items():
            if k.startswith("model.language_model.") or k == "lm_head" or k.startswith("lm_head."):
                tensors[k] = v
        del d
    return tensors


def materialize_nonquant(
    model: nn.Module,
    tensors: dict,
    device: str,
    embed_device: str = "cpu",
    guard_dtype: torch.dtype | None = None,
) -> None:
    if guard_dtype is None:
        guard_dtype = torch.float16
    for name, p in list(model.named_parameters()):
        if p.device.type != "meta":
            continue
        key = hf_to_exl3_key(name)
        if key not in tensors:
            raise KeyError(f"missing non-quantized tensor {key} for HF param {name}")
        t = tensors.pop(key)
        requires_grad = p.requires_grad
        if "embed_tokens" in name or "backbone.embeddings" in name:
            # Preserve native host dtype (e.g. BF16); cast once at GPU boundary in hidden_from_ids.
            new_p = nn.Parameter(t.to(device=embed_device), requires_grad=requires_grad)
        elif "A_log" in name or "dt_bias" in name:
            new_p = nn.Parameter(
                t.to(dtype=torch.float32, device=device), requires_grad=requires_grad
            )
        else:
            cast_t = t.to(dtype=guard_dtype, device=device)
            if cast_t.is_floating_point() and not torch.isfinite(cast_t.float()).all().item():
                raise ValueError(
                    f"non-finite values in non-quantized guard {key} after cast to {guard_dtype}"
                )
            new_p = nn.Parameter(cast_t, requires_grad=requires_grad)
        if "." in name:
            parent_name, attr = name.rsplit(".", 1)
            parent = model.get_submodule(parent_name)
        else:
            parent, attr = model, name
        parent._parameters[attr] = new_p


def build_student_27b(
    hf_dir: str,
    exl3_dir: str,
    device: str = "cuda:0",
    embed_device: str = "cpu",
    trust_remote_code: bool = False,
):
    from exllamav3 import Config
    from exllamav3.modules.quant.exl3 import LinearEXL3 as InnerEXL3
    from transformers import AutoConfig, AutoModelForCausalLM
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5RMSNorm,
        Qwen3_5RMSNormGated,
        Qwen3_5TextRotaryEmbedding,
    )

    t0 = time.time()
    cfg = AutoConfig.from_pretrained(  # nosec B615
        hf_dir, trust_remote_code=bool(trust_remote_code)
    )
    with torch.device("meta"):
        student = AutoModelForCausalLM.from_config(cfg, dtype=torch.float16)
    log(
        f"built meta text model: {type(student).__name__}, layers={len(student.model.layers)}, "
        f"hidden={student.config.hidden_size}"
    )
    tensors = load_text_exl3_tensors(exl3_dir)
    exl3_cfg = Config.from_directory(exl3_dir)
    log(f"loaded EXL3 text tensors: {len(tensors)} keys ({time.time() - t0:.1f}s)")

    exl3_modules = {}
    norm_modules = {}
    for name, module in list(student.named_modules()):
        if isinstance(module, nn.Linear):
            key = hf_to_exl3_key(name)
            if key + ".trellis" not in tensors:
                continue
            suh = tensors.pop(key + ".suh").to(device)
            svh = tensors.pop(key + ".svh").to(device)
            trellis = tensors.pop(key + ".trellis").to(device)
            mcg = tensors.pop(key + ".mcg", None)
            mul1 = tensors.pop(key + ".mul1", None)
            if mcg is not None:
                mcg = mcg.to(device)
            if mul1 is not None:
                mul1 = mul1.to(device)
            in_f, out_f = suh.numel(), svh.numel()
            unit_inner = InnerEXL3(
                exl3_cfg,
                in_f,
                out_f,
                None,
                None,
                None,
                suh=suh,
                svh=torch.ones_like(svh),
                trellis=trellis,
                mcg=mcg,
                mul1=mul1,
                bias=None,
                out_dtype=torch.half,
                key=key,
            )
            unit_layer = EXL3UnitLayer.from_unit_inner(unit_inner)
            new_mod = EXL3LinearModule(unit_layer, svh, key)
            new_mod.suh_mult.data = new_mod.suh_mult.data.to(device)
            _replace_module(student, name, new_mod)
            exl3_modules[key] = new_mod

    for name, module in list(student.named_modules()):
        if type(module) is Qwen3_5RMSNorm:
            key = hf_to_exl3_key(name) + ".weight"
            if key not in tensors:
                raise KeyError(f"missing norm tensor {key}")
            w = tensors.pop(key)
            new_norm = TrainableRMSNorm(module.eps, w)
            new_norm.to(device)
            _replace_module(student, name, new_norm)
            norm_modules[key] = new_norm
        elif type(module) is Qwen3_5RMSNormGated:
            key = hf_to_exl3_key(name) + ".weight"
            if key not in tensors:
                raise KeyError(f"missing gated norm tensor {key}")
            w = tensors.pop(key)
            eps = getattr(module, "variance_epsilon", getattr(module, "eps", 1e-6))
            new_norm = TrainableRMSNormGated(eps, w)
            new_norm.to(device)
            _replace_module(student, name, new_norm)
            norm_modules[key] = new_norm

    materialize_nonquant(student, tensors, device=device, embed_device=embed_device)
    leftover = [
        k for k in tensors if k.endswith((".weight", ".bias")) or ".suh" in k or ".svh" in k
    ]
    if leftover:
        log(f"warning: {len(leftover)} unused text tensors, e.g. {leftover[:5]}")
    del tensors

    rot = Qwen3_5TextRotaryEmbedding(student.model.config)
    student.model.rotary_emb = rot.to(device)
    gdn_info = fp32_state.patch_hf_gdn_fp32(student)
    student.config.use_cache = False
    for p in student.parameters():
        p.requires_grad_(False)
    svh_params, norm_params = [], []
    for m in exl3_modules.values():
        m.svh.requires_grad_(True)
        m.suh_mult.requires_grad_(True)
        svh_params.extend([m.svh, m.suh_mult])
    for m in norm_modules.values():
        m.weight.requires_grad_(True)
        norm_params.append(m.weight)
    # use_reentrant=False is REQUIRED: frozen embed inputs silently zero grads otherwise.
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    n_svh = sum(p.numel() for p in svh_params)
    n_norm = sum(p.numel() for p in norm_params)
    emb = student.model.embed_tokens.weight
    log(
        f"student built in {time.time() - t0:.1f}s: {len(exl3_modules)} EXL3 linears "
        f"({n_svh} svh+suh_mult params), {len(norm_modules)} norms ({n_norm} params), "
        f"embed {tuple(emb.shape)} {emb.dtype} on {emb.device}, gdn={gdn_info}"
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return student, exl3_modules, norm_modules, svh_params, norm_params


def _model_cache_kwargs(model_obj, cache_obj) -> dict:
    """Use HF 5.x ``cache=`` when accepted (avoids deprecation warning), else ``past_key_values=``."""
    try:
        params = inspect.signature(model_obj.forward).parameters
        if "cache" in params:
            return {"cache": cache_obj}
    except (TypeError, ValueError, AttributeError):
        pass
    return {"past_key_values": cache_obj}


def _extract_out_cache(out):
    c = getattr(out, "cache", None)
    if c is not None:
        return c
    return getattr(out, "past_key_values", None)


def hidden_from_ids(
    student,
    ids: torch.Tensor,
    device: str = "cuda:0",
    *,
    eval_chunk_len: int | None = None,
) -> torch.Tensor:
    if ids.dim() == 2:
        ids = ids[0]
    emb = student.model.embed_tokens
    seq_t = int(ids.numel())
    if (
        eval_chunk_len is not None
        and int(eval_chunk_len) > 0
        and seq_t > int(eval_chunk_len)
        and not torch.is_grad_enabled()
    ):
        cl = int(eval_chunk_len)
        past_kv = None
        chunks_out: list[torch.Tensor] = []
        for s in range(0, seq_t, cl):
            e = min(s + cl, seq_t)
            c_ids = ids[s:e]
            x = F.embedding(c_ids.to(emb.weight.device), emb.weight)
            x = x.to(device=device, dtype=torch.float16).unsqueeze(0)
            cache_pos = torch.arange(s, e, dtype=torch.long, device=device)
            out = student.model(
                inputs_embeds=x,
                **_model_cache_kwargs(student.model, past_kv),
                cache_position=cache_pos,
                use_cache=True,
            )
            past_kv = _extract_out_cache(out)
            if past_kv is not None:
                fp32_state.cast_recurrent_to_fp32(past_kv)
            chunks_out.append(out.last_hidden_state[0])
            del x, out
        del past_kv
        return torch.cat(chunks_out, dim=0)
    x = F.embedding(ids.to(emb.weight.device), emb.weight)
    x = x.to(device=device, dtype=torch.float16).unsqueeze(0)
    out = student.model(inputs_embeds=x, use_cache=False)
    return out.last_hidden_state[0]


# ---------------------------------------------------------------------------------------------
# Segments, sampler, eval
# ---------------------------------------------------------------------------------------------


def teacher_topk_from_hidden(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    topk: int = 64,
    chunk_size: int = 256,
    weight_layout: str = "out_in",
    valid_vocab: int | None = None,
) -> dict:
    t = hidden.shape[0]
    idxs, logps, tails = [], [], []
    w = lm_head_weight if lm_head_weight.dtype == torch.float32 else lm_head_weight.float()
    for s in range(0, t, chunk_size):
        h = hidden[s : s + chunk_size].float()
        logits = h @ (w.t() if weight_layout == "out_in" else w)
        logits = mask_padded_vocab(logits, valid_vocab)
        lp = F.log_softmax(logits, dim=-1)
        top_lp, top_i = torch.topk(lp, k=topk, dim=-1)
        tail = torch.clamp(1.0 - top_lp.exp().sum(dim=-1), min=1e-9)
        idxs.append(top_i.to(torch.int32).cpu())
        logps.append(top_lp.to(torch.float16).cpu())
        tails.append(tail.to(torch.float32).cpu())
    del w
    return {"idx": torch.cat(idxs), "logp": torch.cat(logps), "tail": torch.cat(tails)}


def slice_segments(payload: dict):
    doc_ids = payload.get("doc_ids")
    seg_lens = payload["seg_lens"]
    if doc_ids is not None and len(doc_ids) != len(seg_lens):
        raise ValueError(
            f"payload doc_ids length ({len(doc_ids)}) != seg_lens length ({len(seg_lens)})"
        )
    out = []
    off = 0
    for i, (T, dom, src) in enumerate(
        zip(seg_lens, payload["seg_domains"], payload["seg_sources"], strict=False)
    ):
        seg_ids = payload["input_ids"][off : off + T].long()
        seg = {
            "input_ids": seg_ids,
            "idx": payload["idx"][off : off + T].long(),
            "logp": payload["logp"][off : off + T].float(),
            "tail": payload["tail"][off : off + T].float(),
            "gen_mask": payload["gen_mask"][off : off + T].bool(),
            "domain": dom,
            "source": src,
            "content_sha256": hashlib.sha256(
                seg_ids.detach().to(device="cpu", dtype=torch.int64).contiguous().numpy().tobytes()
            ).hexdigest(),
        }
        if doc_ids is not None:
            seg["doc_id"] = doc_ids[i]
        out.append(seg)
        off += T
    return out


def _tag_missing_doc_ids(segs: list[dict], prefix: str) -> list[dict]:
    """Prefix synthetic doc_ids when payloads omit explicit doc_ids; preserve explicit ones."""
    out = []
    for i, seg in enumerate(segs):
        if "doc_id" in seg and seg["doc_id"] is not None:
            out.append(seg)
        else:
            copy_seg = dict(seg)
            copy_seg["doc_id"] = f"{prefix}:{seg.get('domain', 'doc')}:{seg.get('source', 's')}:{i}"
            out.append(copy_seg)
    return out


def make_eval_sets(segments):
    by_dom = defaultdict(list)
    for s in segments:
        by_dom[s["domain"]].append(s)
    return dict(by_dom)


class BalancedSampler:
    def __init__(self, segments, weights=None, seed=0):
        if not segments:
            raise ValueError("BalancedSampler requires at least one segment")
        self.rng = random.Random(seed)  # noqa: S311
        self.by_dom = defaultdict(list)
        for s in segments:
            self.by_dom[s["domain"]].append(s)
        self.domains = sorted(self.by_dom)
        self.weights = weights if weights is not None else {d: 1.0 for d in self.domains}
        for d in self.domains:
            w = float(self.weights.get(d, 1.0))
            if not math.isfinite(w) or w < 0.0:
                raise ValueError(
                    f"BalancedSampler weight for domain {d!r} must be finite >= 0, got {w!r}"
                )
        tot = sum(float(self.weights.get(d, 1.0)) for d in self.domains)
        if tot <= 0.0:
            raise ValueError("BalancedSampler total weight across available domains must be > 0")
        self.orders = {d: [] for d in self.domains}
        self.pos = {d: 0 for d in self.domains}

    def next(self):
        ds = [d for d in self.domains if self.by_dom[d]]
        if not ds:
            raise ValueError("BalancedSampler has no available segments")
        tot = sum(float(self.weights.get(d, 1.0)) for d in ds)
        if not math.isfinite(tot) or tot <= 0.0:
            raise ValueError("BalancedSampler total domain weight must be finite and > 0")
        r = self.rng.random() * tot
        acc = 0.0
        chosen = ds[-1]
        for d in ds:
            acc += float(self.weights.get(d, 1.0))
            if r <= acc:
                chosen = d
                break
        if self.pos[chosen] >= len(self.orders[chosen]):
            order = list(self.by_dom[chosen])
            self.rng.shuffle(order)
            self.orders[chosen] = order
            self.pos[chosen] = 0
        seg = self.orders[chosen][self.pos[chosen]]
        self.pos[chosen] += 1
        return seg


@_no_grad
def evaluate_domains(
    student_hidden_fn,
    project_fn,
    eval_sets,
    chunk_size: int = 256,
    valid_vocab: int | None = None,
) -> dict:
    per_domain = {}
    pooled = []
    for domain, batches in eval_sets.items():
        kls = []
        top1_ok = top1_n = 0
        for b in batches:
            hidden = student_hidden_fn(b["input_ids"])
            t = hidden.shape[0]
            for s, logits in iter_chunk_logits(hidden, project_fn, chunk_size):
                e = min(s + chunk_size, t)
                tm = b["gen_mask"][s:e].bool()
                masked_logits = mask_padded_vocab(logits, valid_vocab)
                _rl, row_kl, mask = dynamic_kl_from_logits(
                    masked_logits,
                    b["idx"][s:e],
                    b["logp"][s:e],
                    None if b.get("tail") is None else b["tail"][s:e],
                    gen_mask=tm,
                    student_topk=0,
                    valid_vocab=valid_vocab,
                )
                kls.append(row_kl[mask].cpu())
                pred = masked_logits.argmax(dim=-1)
                agree = (pred == b["idx"][s:e, 0].to(logits.device)).float() * mask.float()
                top1_ok += float(agree.sum().item())
                top1_n += int(mask.sum().item())
        kl_cat = torch.cat(kls) if kls else torch.zeros(0)
        pooled.append(kl_cat)
        per_domain[domain] = {**kld_summary(kl_cat), "top1": top1_ok / max(top1_n, 1)}
    pooled_kl = torch.cat(pooled) if pooled else torch.zeros(0)
    return {"domains": per_domain, "pooled": kld_summary(pooled_kl)}


@_no_grad
def evaluate_docs_from_hidden(
    student_hidden_fn,
    project_fn,
    segments: list[dict],
    *,
    chunk_size: int = 256,
    valid_vocab: int | None = None,
    long_token_threshold: int = 2051,
) -> tuple[list[dict], float]:
    """Score per-document KL sums and pooled p99.9 in ``accept_gate.lockbox_gate_v2`` schema."""
    docs: list[dict] = []
    pooled_kls: list[torch.Tensor] = []
    for i, seg in enumerate(segments):
        hidden = student_hidden_fn(seg["input_ids"])
        t = hidden.shape[0]
        doc_kl_sum = 0.0
        doc_tok_cnt = 0
        for s, logits in iter_chunk_logits(hidden, project_fn, chunk_size):
            e = min(s + chunk_size, t)
            tm = seg["gen_mask"][s:e].bool()
            masked_logits = mask_padded_vocab(logits, valid_vocab)
            _rl, row_kl, mask = dynamic_kl_from_logits(
                masked_logits,
                seg["idx"][s:e],
                seg["logp"][s:e],
                None if seg.get("tail") is None else seg["tail"][s:e],
                gen_mask=tm,
                student_topk=0,
                valid_vocab=valid_vocab,
            )
            sel_kl = row_kl[mask].detach().cpu()
            doc_kl_sum += float(sel_kl.double().sum().item())
            doc_tok_cnt += int(sel_kl.numel())
            pooled_kls.append(sel_kl)
        if doc_tok_cnt == 0:
            raise ValueError(f"evaluate_docs_from_hidden scored 0 tokens for segment index {i}")
        doc_id = str(
            seg.get("doc_id") or f"{seg.get('domain', 'doc')}:{seg.get('source', 's')}:{i}"
        )
        doc_entry = {
            "doc_id": doc_id,
            "domain": str(seg["domain"]),
            "tokens": int(doc_tok_cnt),
            "kl_sum": float(doc_kl_sum),
            "is_long": bool(len(seg["input_ids"]) > int(long_token_threshold)),
        }
        if seg.get("content_sha256"):
            doc_entry["content_sha256"] = str(seg["content_sha256"])
        docs.append(doc_entry)
    pooled_cat = torch.cat(pooled_kls) if pooled_kls else torch.zeros(0)
    pooled_p999 = float(kld_summary(pooled_cat)["p99_9"])
    return docs, pooled_p999


@_no_grad
def eval_docs_27b(
    student,
    exl3_modules,
    segs,
    device="cuda:0",
    chunk_size=256,
    valid_vocab: int | None = None,
    long_token_threshold: int = 2051,
    eval_chunk_len: int | None = None,
) -> tuple[list[dict], float]:
    lm_head = exl3_modules["lm_head"]
    was_training = student.training
    student.eval()

    def hidden_fn(ids):
        return hidden_from_ids(student, ids, device=device, eval_chunk_len=eval_chunk_len)

    def project_fn(h_chunk):
        h_scaled = h_chunk * lm_head.suh_mult.to(h_chunk.dtype)
        return EXL3SVHFunction.apply(h_scaled, lm_head.unit_layer, lm_head.svh)

    lm_head.unit_layer.cache_weight(True)
    try:
        return evaluate_docs_from_hidden(
            hidden_fn,
            project_fn,
            segs,
            chunk_size=chunk_size,
            valid_vocab=valid_vocab,
            long_token_threshold=long_token_threshold,
        )
    finally:
        lm_head.unit_layer.cache_weight(False)
        student.train(was_training)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@_no_grad
def eval_student_27b(
    student,
    exl3_modules,
    eval_segs,
    device="cuda:0",
    chunk_size=256,
    valid_vocab: int | None = None,
    eval_chunk_len: int | None = None,
):
    lm_head = exl3_modules["lm_head"]
    was_training = student.training
    student.eval()

    def hidden_fn(ids):
        return hidden_from_ids(student, ids, device=device, eval_chunk_len=eval_chunk_len)

    def project_fn(h_chunk):
        h_scaled = h_chunk * lm_head.suh_mult.to(h_chunk.dtype)
        return EXL3SVHFunction.apply(h_scaled, lm_head.unit_layer, lm_head.svh)

    eval_sets = make_eval_sets(eval_segs)
    lm_head.unit_layer.cache_weight(True)
    try:
        res = evaluate_domains(
            hidden_fn, project_fn, eval_sets, chunk_size=chunk_size, valid_vocab=valid_vocab
        )
    finally:
        lm_head.unit_layer.cache_weight(False)
        student.train(was_training)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    tot = ok = 0.0
    for st in res["domains"].values():
        n = float(st.get("count", 0))
        tot += n
        ok += float(st.get("top1", 0.0)) * n
    res["pooled"]["top1"] = ok / max(tot, 1.0)
    return res


# ---------------------------------------------------------------------------------------------
# Stabilized config + training
# ---------------------------------------------------------------------------------------------


@dataclass
class RecoverConfig:
    lr_svh: float = 2.5e-4
    lr_norm: float = 2.5e-5
    weight_decay: float = 0.0
    dense_anchor_l2: float = 0.0
    betas: tuple[float, float] = (0.9, 0.95)
    warmup_frac: float = 0.08
    grad_clip: float = 0.5
    grad_accum: int = 4
    lm_head_chunk: int = 256
    student_topk: int = 16
    teacher_topk: int = 64
    seq_cap: int = 4096
    chunk_len: int = 4096
    alpha_fallback: tuple[float, ...] = (1.0, 0.75, 0.5)
    device_vram_gb: float = 24.0
    enable_tbptt: bool = False
    tbptt_phase_a_steps: int = 50
    tbptt_long_prefix_len: int = 12288
    tbptt_long_prefix_every: int = 4
    indexer_compress_ratio: int = 4

    def validate(self):
        if isinstance(self.seq_cap, bool) or int(self.seq_cap) < 1:
            raise ValueError(f"seq_cap must be >= 1, got {self.seq_cap}")
        if isinstance(self.chunk_len, bool) or int(self.chunk_len) < 1:
            raise ValueError(f"chunk_len must be >= 1, got {self.chunk_len}")
        if isinstance(self.grad_accum, bool) or int(self.grad_accum) < 1:
            raise ValueError(f"grad_accum must be >= 1, got {self.grad_accum}")
        if isinstance(self.lm_head_chunk, bool) or int(self.lm_head_chunk) < 1:
            raise ValueError(f"lm_head_chunk must be >= 1, got {self.lm_head_chunk}")
        lr_svh = float(self.lr_svh)
        if not math.isfinite(lr_svh) or not (2e-4 <= lr_svh <= 3e-4):
            raise ValueError(f"lr_svh {self.lr_svh} outside stabilized range [2e-4, 3e-4]")
        lr_norm = float(self.lr_norm)
        if not math.isfinite(lr_norm) or lr_norm < 0.0:
            raise ValueError(f"lr_norm must be finite and >= 0, got {self.lr_norm}")
        wf = float(self.warmup_frac)
        if not math.isfinite(wf) or not (0.0 <= wf <= 1.0):
            raise ValueError(f"warmup_frac must be finite in [0, 1], got {self.warmup_frac}")
        gc_val = float(self.grad_clip)
        if not math.isfinite(gc_val) or gc_val <= 0.0 or gc_val > 0.5 + 1e-9:
            raise ValueError(f"grad_clip {self.grad_clip} must be finite in (0, 0.5]")
        vram_gb = float(self.device_vram_gb)
        if not math.isfinite(vram_gb) or vram_gb <= 0.0:
            raise ValueError(f"device_vram_gb must be finite and > 0, got {self.device_vram_gb}")
        if int(self.chunk_len) > 4096 and vram_gb <= 24.5:
            raise ValueError("chunk_len > 4096 unsafe on 24 GB")
        if float(self.dense_anchor_l2) < 0.0 or not math.isfinite(float(self.dense_anchor_l2)):
            raise ValueError(f"dense_anchor_l2 must be finite and >= 0, got {self.dense_anchor_l2}")
        return self


def cosine_lr(step: int, total_steps: int, base_lr: float, warmup_frac: float = 0.08) -> float:
    total_steps = max(int(total_steps), 1)
    warmup = max(1, int(round(total_steps * float(warmup_frac))))
    if step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def make_optimizer(svh_params, norm_params, cfg: RecoverConfig):
    groups = []
    if svh_params:
        groups.append({"params": svh_params, "lr": cfg.lr_svh, "name": "svh"})
    if norm_params:
        groups.append({"params": norm_params, "lr": cfg.lr_norm, "name": "norm"})
    if not groups:
        raise ValueError("no trainable parameters")
    return torch.optim.AdamW(groups, lr=cfg.lr_svh, betas=cfg.betas, weight_decay=cfg.weight_decay)


def snapshot_params(exl3_modules: dict, norm_modules: dict) -> dict:
    return {
        "svh": {k: m.svh.detach().cpu().float().clone() for k, m in exl3_modules.items()},
        "suh_mult": {k: m.suh_mult.detach().cpu().float().clone() for k, m in exl3_modules.items()},
        "norms": {k: m.weight.detach().cpu().float().clone() for k, m in norm_modules.items()},
    }


def apply_params(exl3_modules: dict, norm_modules: dict, params: dict) -> dict:
    """Apply params dict (svh/suh_mult/norms; missing keys untouched)."""
    counts = {"svh": 0, "suh_mult": 0, "norms": 0}
    with torch.no_grad():
        for key, mod in exl3_modules.items():
            if key in params.get("svh", {}):
                mod.svh.copy_(params["svh"][key].float().to(mod.svh.device).to(mod.svh.dtype))
                counts["svh"] += 1
            if key in params.get("suh_mult", {}):
                mod.suh_mult.copy_(
                    params["suh_mult"][key].float().to(mod.suh_mult.device).to(mod.suh_mult.dtype)
                )
                counts["suh_mult"] += 1
        for key, mod in norm_modules.items():
            if key in params.get("norms", {}):
                mod.weight.copy_(
                    params["norms"][key].float().to(mod.weight.device).to(mod.weight.dtype)
                )
                counts["norms"] += 1
    return counts


def filter_nonzero_mask_segments(segs: list[dict], seq_cap: int) -> list[dict]:
    """Pre-filter segments to guarantee > 0 masked tokens after truncation to ``seq_cap`` (B9)."""
    out: list[dict] = []
    cap = int(seq_cap)
    for s in segs:
        gm = s["gen_mask"]
        if len(s["input_ids"]) > cap:
            gm = gm[:cap].clone()
            gm[-1] = False
        if int(gm.bool().sum().item()) > 0:
            out.append(s)
    if not out:
        raise ValueError(f"all {len(segs)} segments have 0 masked tokens after seq_cap={cap}")
    return out


def apply_dense_anchor_l2(
    params: list[torch.nn.Parameter],
    anchors: list[torch.Tensor],
    anchor_l2: float,
) -> None:
    """Add anchored L2 gradient ``anchor_l2 * (p - p_0)`` in place for dense params with grads."""
    lam = float(anchor_l2)
    if lam <= 0.0:
        return
    with torch.no_grad():
        for p, a0 in zip(params, anchors, strict=True):
            if p.grad is None:
                continue
            p.grad.add_(
                p.detach().float().sub(a0.to(device=p.device, dtype=torch.float32)), alpha=lam
            )


def _draw_step_segments(
    sampler: BalancedSampler,
    grad_accum: int,
    step_cap: int,
    step_chunk: int,
    step_prefix: int,
    *,
    align_prefix_ratio: int = 1,
    max_retries: int = 16,
) -> tuple[list[tuple[dict, int, int]], int]:
    """Draw ``grad_accum`` segments with > 0 grad-eligible masked tokens and sum the exact count."""
    selected: list[tuple[dict, int, int]] = []
    total_masked = 0
    for _ in range(int(grad_accum)):
        chosen: tuple[dict, int, int] | None = None
        for _attempt in range(max(1, int(max_retries))):
            seg = sampler.next()
            ids, idx, logp, tail, gm = (
                seg["input_ids"],
                seg["idx"],
                seg["logp"],
                seg["tail"],
                seg["gen_mask"],
            )
            if ids.numel() > step_cap:
                ids = ids[:step_cap]
                idx = idx[:step_cap]
                logp = logp[:step_cap]
                tail = tail[:step_cap]
                gm = gm[:step_cap].clone()
                gm[-1] = False
            seq_t = int(ids.numel())
            if int(step_prefix) >= seq_t:
                eff_prefix = max(0, seq_t - 1)
                if align_prefix_ratio > 1:
                    eff_prefix = (eff_prefix // align_prefix_ratio) * align_prefix_ratio
            else:
                eff_prefix = int(step_prefix)
            gm_grad = gm if (eff_prefix == 0 and seq_t <= int(step_chunk)) else gm[eff_prefix:seq_t]
            n_grad = int(gm_grad.bool().sum().item())
            if n_grad > 0:
                seg_copy = dict(seg)
                seg_copy["input_ids"] = ids
                seg_copy["idx"] = idx
                seg_copy["logp"] = logp
                seg_copy["tail"] = tail
                seg_copy["gen_mask"] = gm
                chosen = (seg_copy, eff_prefix, n_grad)
                break
            if eff_prefix > 0 and int(gm.bool().sum().item()) > 0:
                # Keep as candidate only after retries exhaust; keep trying for a non-empty suffix first.
                if chosen is None:
                    seg_copy = dict(seg)
                    seg_copy["input_ids"] = ids
                    seg_copy["idx"] = idx
                    seg_copy["logp"] = logp
                    seg_copy["tail"] = tail
                    seg_copy["gen_mask"] = gm
                    chosen = (seg_copy, 0, int(gm.bool().sum().item()))
        if chosen is None:
            raise ValueError(
                f"unable to draw a segment with > 0 masked tokens for step_cap={step_cap}, "
                f"step_prefix={step_prefix}"
            )
        selected.append(chosen)
        total_masked += chosen[2]
    return selected, total_masked


def _train_segment_27b(
    student,
    lm_head,
    seg: dict,
    *,
    cap: int,
    chunk_len: int,
    prefix_no_grad_len: int,
    lm_head_chunk: int,
    student_topk: int,
    loss_scale: float,
    device: str,
    valid_vocab: int | None,
    device_vram_gb: float = 24.0,
    total_masked_tokens: int | None = None,
    enable_tbptt: bool | None = None,
) -> dict:
    """Run one segment (single-chunk or warm-state chunked TBPTT) and accumulate grads."""
    from . import tbptt_cache

    ids, idx, logp, tail, gm = (
        seg["input_ids"],
        seg["idx"],
        seg["logp"],
        seg["tail"],
        seg["gen_mask"],
    )
    if ids.numel() > cap:
        ids, idx, logp, tail = ids[:cap], idx[:cap], logp[:cap], tail[:cap]
        gm = gm[:cap].clone()
        gm[-1] = False
    seq_t = int(ids.numel())
    eff_prefix = min(int(prefix_no_grad_len), max(0, seq_t - 1))
    use_single_chunk = (enable_tbptt is False and eff_prefix == 0) or (
        eff_prefix == 0 and seq_t <= int(chunk_len)
    )
    if use_single_chunk:
        if int(gm.bool().sum().item()) == 0:
            raise ValueError("segment has 0 masked tokens after truncation")
        hidden = hidden_from_ids(student, ids.to(device), device=device)
        metrics: dict = {}
        loss = chunked_lm_head_dynamic_kl(
            hidden,
            lm_head.unit_layer,
            lm_head.svh,
            idx.to(device),
            logp.to(device),
            tail.to(device),
            gm.to(device),
            chunk_size=lm_head_chunk,
            student_topk=student_topk,
            loss_scale=loss_scale,
            metrics=metrics,
            suh_mult=lm_head.suh_mult,
            valid_vocab=valid_vocab,
            total_masked_tokens=total_masked_tokens,
        )
        loss.backward()
        del hidden, loss
        return metrics

    # Warm-state chunked TBPTT: no_grad prefix builds FP32 boundary state; backward chunks
    # run <= chunk_len without mutating prefix snapshot across gradient-checkpoint recompute.
    chunks = tbptt_cache.plan_tbptt_chunks(
        seq_t,
        chunk_len=int(chunk_len),
        prefix_no_grad_len=eff_prefix,
        device_vram_gb=float(device_vram_gb),
        indexer_compress_ratio=1,
    )
    total_grad_masked = sum(
        int(gm[c["start"] : c["end"]].bool().sum().item()) for c in chunks if c["requires_grad"]
    )
    if total_grad_masked <= 0:
        raise ValueError("TBPTT backward chunks have 0 masked tokens")
    eff_norm_denom = (
        int(total_masked_tokens)
        if (total_masked_tokens is not None and int(total_masked_tokens) > 0)
        else total_grad_masked
    )

    emb = student.model.embed_tokens
    past_kv = None
    snapshot = None
    total_loss_num = total_kl_num = 0.0
    total_cnt = 0
    for ch in chunks:
        s, e = int(ch["start"]), int(ch["end"])
        c_ids = ids[s:e]
        x = F.embedding(c_ids.to(emb.weight.device), emb.weight)
        x = x.to(device=device, dtype=torch.float16).unsqueeze(0)
        cache_pos = torch.arange(s, e, dtype=torch.long, device=device)
        if not ch["requires_grad"]:
            was_training = student.training
            student.eval()
            try:
                with torch.no_grad():
                    out = student.model(
                        inputs_embeds=x,
                        **_model_cache_kwargs(student.model, past_kv),
                        cache_position=cache_pos,
                        use_cache=True,
                    )
                    past_kv = _extract_out_cache(out)
                    if past_kv is not None:
                        fp32_state.cast_recurrent_to_fp32(past_kv)
                        snapshot = tbptt_cache.snapshot_from_hf_cache(
                            past_kv,
                            past_len=e,
                            indexer_compress_ratio=1,
                        )
            finally:
                student.train(was_training)
            del x, out
            continue

        c_gm = gm[s:e]
        c_cnt = int(c_gm.bool().sum().item())
        if c_cnt == 0:
            was_training = student.training
            student.eval()
            try:
                with torch.no_grad():
                    out = student.model(
                        inputs_embeds=x,
                        **_model_cache_kwargs(student.model, past_kv),
                        cache_position=cache_pos,
                        use_cache=True,
                    )
                    past_kv = _extract_out_cache(out)
                    if past_kv is not None:
                        fp32_state.cast_recurrent_to_fp32(past_kv)
                        snapshot = tbptt_cache.snapshot_from_hf_cache(
                            past_kv,
                            past_len=e,
                            indexer_compress_ratio=1,
                        )
            finally:
                student.train(was_training)
            del x, out
            continue

        # Free mutable HF prefix cache before the final backward chunk (reduces peak VRAM ~0.9 GB).
        if e >= seq_t and past_kv is not None:
            past_kv = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Pass detached snapshot-cloned cache into backward chunk (non-mutating wrt prefix).
        chunk_cache = None
        if snapshot is not None:
            chunk_cache = tbptt_cache.SnapshotHybridCache(
                snapshot.clone_detached(),
                chunk_len=e - s,
                enforce_qsa_alignment=False,
            )
        with tbptt_cache.allow_snapshot_cache_with_checkpointing(student):
            out = student.model(
                inputs_embeds=x,
                **_model_cache_kwargs(student.model, chunk_cache),
                cache_position=cache_pos,
                use_cache=False,
            )
        hidden = out.last_hidden_state[0]
        if chunk_cache is not None:
            chunk_cache.assert_snapshot_unchanged()
        m_ch: dict = {}
        loss = chunked_lm_head_dynamic_kl(
            hidden,
            lm_head.unit_layer,
            lm_head.svh,
            idx[s:e].to(device),
            logp[s:e].to(device),
            tail[s:e].to(device),
            c_gm.to(device),
            chunk_size=lm_head_chunk,
            student_topk=student_topk,
            loss_scale=loss_scale,
            metrics=m_ch,
            suh_mult=lm_head.suh_mult,
            valid_vocab=valid_vocab,
            total_masked_tokens=eff_norm_denom,
        )
        loss.backward()
        total_loss_num += float(m_ch["loss_mean"]) * int(m_ch["count"])
        total_kl_num += float(m_ch["kl_mean"]) * int(m_ch["count"])
        total_cnt += int(m_ch["count"])
        del x, out, hidden, loss
        # If more chunks follow, advance detached boundary state in no_grad without grad graph.
        if e < seq_t:
            was_training = student.training
            student.eval()
            try:
                with torch.no_grad():
                    x_ng = F.embedding(c_ids.to(emb.weight.device), emb.weight)
                    x_ng = x_ng.to(device=device, dtype=torch.float16).unsqueeze(0)
                    out_ng = student.model(
                        inputs_embeds=x_ng,
                        **_model_cache_kwargs(student.model, past_kv),
                        cache_position=cache_pos,
                        use_cache=True,
                    )
                    past_kv = _extract_out_cache(out_ng)
                    if past_kv is not None:
                        fp32_state.cast_recurrent_to_fp32(past_kv)
                        snapshot = tbptt_cache.snapshot_from_hf_cache(
                            past_kv,
                            past_len=e,
                            indexer_compress_ratio=1,
                        )
            finally:
                student.train(was_training)
            del x_ng, out_ng

    return {
        "loss_mean": total_loss_num / max(total_cnt, 1),
        "kl_mean": total_kl_num / max(total_cnt, 1),
        "count": total_cnt,
    }


def train_student_27b(
    student,
    exl3_modules,
    norm_modules,
    cfg: RecoverConfig,
    train_segs,
    steps: int,
    seed: int = 0,
    log_every: int = 2,
    work_dir: str | None = None,
    mid_steps: tuple[int, ...] = (48,),
    eval_fn: Callable[[int], dict] | None = None,
    eval_steps: tuple[int, ...] = (),
    device: str = "cuda:0",
    valid_vocab: int | None = None,
) -> tuple[list, dict, list[int]]:
    from . import tbptt_cache

    lm_head = exl3_modules["lm_head"]
    train_segs = filter_nonzero_mask_segments(train_segs, int(cfg.seq_cap))
    has_rollouts = any(str(s.get("domain", "")).startswith("rollout_") for s in train_segs)
    if has_rollouts:
        weights = {
            "prose": 0.10,
            "code": 0.10,
            "math": 0.05,
            "agentic": 0.05,
            "chat_multi": 0.10,
            "rollout_agentic": 0.25,
            "rollout_math": 0.125,
            "rollout_prose": 0.125,
        }
    else:
        weights = {"prose": 0.25, "code": 0.25, "math": 0.15, "agentic": 0.20, "chat_multi": 0.15}
    sampler = BalancedSampler(train_segs, weights=weights, seed=seed)
    svh_params = [m.svh for m in exl3_modules.values()] + [
        m.suh_mult for m in exl3_modules.values()
    ]
    norm_params = [
        p for p in student.parameters() if p.requires_grad and not any(p is q for q in svh_params)
    ]
    opt = make_optimizer(svh_params, norm_params, cfg)
    dense_anchors = (
        [p.detach().float().cpu().clone() for p in svh_params]
        if float(cfg.dense_anchor_l2) > 0.0
        else []
    )
    student.train()
    history = []
    mid_evals = {}
    saved_mid_steps: list[int] = []
    skipped_nonfinite_steps = 0
    mid_steps = set(int(x) for x in mid_steps)
    eval_steps = set(int(x) for x in eval_steps)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for step in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        for g in opt.param_groups:
            base = cfg.lr_svh if g.get("name") == "svh" else cfg.lr_norm
            g["lr"] = cosine_lr(step, steps, base, cfg.warmup_frac)
        if cfg.enable_tbptt:
            sched = tbptt_cache.phase_schedule_for_step(
                step,
                int(steps),
                phase_a_steps=int(cfg.tbptt_phase_a_steps),
                phase_a_seq=min(2048, int(cfg.seq_cap)),
                phase_b_chunk=int(cfg.chunk_len),
                phase_b_seq=int(cfg.seq_cap),
                long_prefix_len=int(cfg.tbptt_long_prefix_len),
                long_backward_len=int(cfg.chunk_len),
                long_prefix_every=int(cfg.tbptt_long_prefix_every),
            )
            step_cap = min(int(cfg.seq_cap), int(sched["seq_len"]))
            step_chunk = int(sched["chunk_len"])
            raw_prefix = int(sched["prefix_no_grad_len"])
            step_prefix = (
                0 if step_cap <= step_chunk else min(raw_prefix, max(0, step_cap - step_chunk))
            )
        else:
            step_cap = int(cfg.seq_cap)
            step_chunk = int(cfg.chunk_len)
            step_prefix = 0
        step_loss_num = step_kl_num = 0.0
        step_cnt = 0
        step_segs, step_total_masked = _draw_step_segments(
            sampler,
            int(cfg.grad_accum),
            step_cap,
            step_chunk,
            step_prefix,
            align_prefix_ratio=1,
        )
        for seg, eff_prefix, _seg_masked in step_segs:
            metrics = _train_segment_27b(
                student,
                lm_head,
                seg,
                cap=step_cap,
                chunk_len=step_chunk,
                prefix_no_grad_len=eff_prefix,
                lm_head_chunk=cfg.lm_head_chunk,
                student_topk=cfg.student_topk,
                loss_scale=1.0,
                device=device,
                valid_vocab=valid_vocab,
                device_vram_gb=float(cfg.device_vram_gb),
                total_masked_tokens=step_total_masked,
                enable_tbptt=bool(cfg.enable_tbptt),
            )
            cnt_i = int(metrics["count"])
            step_loss_num += float(metrics["loss_mean"]) * cnt_i
            step_kl_num += float(metrics["kl_mean"]) * cnt_i
            step_cnt += cnt_i
        denom = max(step_cnt, 1)
        mean_step_loss = step_loss_num / denom
        mean_step_kl = step_kl_num / denom
        if dense_anchors:
            apply_dense_anchor_l2(svh_params, dense_anchors, float(cfg.dense_anchor_l2))
        if (
            valid_vocab is not None
            and lm_head.svh.grad is not None
            and 0 < int(valid_vocab) < lm_head.svh.numel()
        ):
            lm_head.svh.grad[int(valid_vocab) :] = 0.0
        trainable = [p for p in student.parameters() if p.requires_grad]
        gn_val, stepped = guarded_optimizer_step(opt, trainable, cfg.grad_clip, mean_step_loss)
        if not stepped:
            skipped_nonfinite_steps += 1
            log(
                f"warning: step {step + 1} non-finite loss/grad "
                f"(loss={mean_step_loss}, grad_norm={gn_val}); skipping opt.step() "
                f"(skipped_nonfinite_steps={skipped_nonfinite_steps})"
            )
        rec = {
            "step": step + 1,
            "loss": mean_step_loss,
            "kl": mean_step_kl,
            "count": step_cnt,
            "grad_norm": gn_val,
            "skipped_nonfinite": not stepped,
            "skipped_nonfinite_steps": skipped_nonfinite_steps,
            "lr_svh": opt.param_groups[0]["lr"],
            "vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)
            if torch.cuda.is_available()
            else 0.0,
            "sec": round(time.time() - t0, 1),
        }
        history.append(rec)
        if work_dir and (
            (step + 1) in mid_steps or (eval_fn is not None and (step + 1) in eval_steps)
        ):
            path = os.path.join(work_dir, f"trained_params_step{step + 1}.pt")
            atomic_torch_save(
                {**snapshot_params(exl3_modules, norm_modules), "step": step + 1}, path
            )
            saved_mid_steps.append(int(step + 1))
            log(f"saved mid-run checkpoint step {step + 1}: {path}")
        if work_dir and eval_fn is not None and (step + 1) in eval_steps:
            res = eval_fn(step + 1)
            mid_evals[step + 1] = res
            p = res["pooled"]
            log(
                f"mid-eval step {step + 1}: pooled mean={p['mean']:.5f} "
                f"median={p['median']:.5f} p99.9={p['p99_9']:.5f} max={p['max']:.4f} "
                f"top1={p.get('top1', 0.0):.4f}"
            )
            for d, st in res["domains"].items():
                log(
                    f"  mid {step + 1} {d}: mean={st['mean']:.5f} p99.9={st['p99_9']:.5f} "
                    f"max={st['max']:.4f} top1={st['top1']:.4f}"
                )
        if (step + 1) % log_every == 0 or step == 0 or step == steps - 1:
            log(
                f"step {rec['step']}/{steps} loss={rec['loss']:.4f} kl={rec['kl']:.4f} "
                f"grad={rec['grad_norm']:.3f} lr={rec['lr_svh']:.2e} "
                f"vram={rec['vram_gb']}GB seq_cap={cfg.seq_cap} t={rec['sec']}s"
            )
    student.eval()
    return history, mid_evals, saved_mid_steps


def guarded_optimizer_step(
    opt: torch.optim.Optimizer,
    params: list[torch.nn.Parameter],
    grad_clip: float,
    loss_value: float,
) -> tuple[float, bool]:
    """Clip grads and call opt.step() only when loss, grad_norm, and all grads are finite.

    Returns ``(grad_norm, stepped)``. On any non-finite value, clears grads and skips ``opt.step()``.
    """
    gn = torch.nn.utils.clip_grad_norm_(params, grad_clip)
    gn_val = float(gn.item() if torch.is_tensor(gn) else gn)
    loss_ok = math.isfinite(float(loss_value))
    gn_ok = math.isfinite(gn_val)
    grads_ok = all(torch.isfinite(p.grad).all().item() for p in params if p.grad is not None)
    if not (loss_ok and gn_ok and grads_ok):
        opt.zero_grad(set_to_none=True)
        return gn_val, False
    opt.step()
    return gn_val, True


# ---------------------------------------------------------------------------------------------
# High-level recovery + gate + export
# ---------------------------------------------------------------------------------------------


def _truncate_eval_segments_27b(eval_segs: list[dict], seq_cap: int) -> list[dict]:
    out = []
    for s in eval_segs:
        if len(s["input_ids"]) > seq_cap:
            s = dict(s)
            for k in ("input_ids", "idx", "logp", "tail", "gen_mask"):
                s[k] = s[k][:seq_cap]
            s["gen_mask"] = s["gen_mask"].clone()
            s["gen_mask"][-1] = False
        if int(s["gen_mask"].bool().sum().item()) > 0:
            out.append(s)
    if not out:
        raise ValueError(
            f"all eval segments had 0 masked tokens after truncation to seq_cap={seq_cap}"
        )
    return out


def _check_teacher_vocab_alignment(
    payload: dict,
    valid_vocab: int | None,
    label: str,
    *,
    raw_padded: bool = False,
) -> None:
    if "valid_vocab" not in payload:
        if valid_vocab is not None and not raw_padded:
            log(
                f"WARNING: {label} legacy payload omits 'valid_vocab' metadata "
                f"(student valid_vocab={valid_vocab}); regenerate targets with current CLI "
                "to enforce strict padded-vocab alignment",
                "onq-vocab",
            )
        return
    p_vv = payload.get("valid_vocab")
    if p_vv != valid_vocab:
        if raw_padded:
            hint = (
                "regenerate targets with --raw-padded-vocab, or omit --raw-padded-vocab "
                f"to match payload valid_vocab={p_vv!r}"
            )
        else:
            hint = (
                "regenerate targets with matching masking or pass "
                "--raw-padded-vocab / --valid-vocab"
            )
        raise ValueError(
            f"{label} payload valid_vocab={p_vv!r} does not match student valid_vocab={valid_vocab!r}; "
            f"{hint}"
        )


def run_recovery(args) -> dict:
    from . import calibrate, eval_suite

    os.makedirs(args.work_dir, exist_ok=True)
    if args.export and args.out_dir and os.path.exists(args.out_dir):
        # Fail fast before training: export_patched_model refuses to overwrite an existing
        # directory, and the cleanup path must never delete a pre-existing user directory.
        raise FileExistsError(f"export out_dir already exists: {args.out_dir}")
    device = str(getattr(args, "device", "cuda:0") or "cuda:0")
    trust_remote_code = bool(getattr(args, "trust_remote_code", False))
    raw_padded = bool(getattr(args, "raw_padded_vocab", False))
    # Pre-check tokenizer before spending GPU hours (prevents post-training verify_stock_load failure).
    if (
        getattr(args, "export", False)
        and getattr(args, "exl3_dir", None)
        and Path(args.exl3_dir).is_dir()
    ):
        eval_suite.load_hf_tokenizer(args.exl3_dir, trust_remote_code=trust_remote_code)
    calib_lockbox = getattr(args, "calib_lockbox", None)
    lockbox_resamples = int(getattr(args, "lockbox_resamples", 10000))
    if calib_lockbox is not None:
        raw_resamples = getattr(args, "lockbox_resamples", 10000)
        if isinstance(raw_resamples, bool) or int(raw_resamples) < 100:
            raise ValueError(
                f"lockbox_resamples must be an integer >= 100 when --calib-lockbox is set, "
                f"got {raw_resamples!r}"
            )
        lockbox_resamples = int(raw_resamples)
        if not os.path.exists(calib_lockbox):
            raise FileNotFoundError(f"calib lockbox file not found: {calib_lockbox}")
    calibrate.set_deterministic(args.seed)
    train_payload = torch.load(args.calib_train, map_location="cpu", weights_only=True)
    eval_payload = torch.load(args.calib_eval, map_location="cpu", weights_only=True)
    lockbox_payload = (
        torch.load(calib_lockbox, map_location="cpu", weights_only=True)
        if calib_lockbox is not None
        else None
    )
    req_valid_vocab = getattr(args, "valid_vocab", None)
    if raw_padded:
        valid_vocab = None
    elif req_valid_vocab is not None:
        valid_vocab = int(req_valid_vocab)
    elif "valid_vocab" in train_payload:
        valid_vocab = train_payload["valid_vocab"]
    else:
        valid_vocab = None
    _check_teacher_vocab_alignment(train_payload, valid_vocab, "calib_train", raw_padded=raw_padded)
    _check_teacher_vocab_alignment(eval_payload, valid_vocab, "calib_eval", raw_padded=raw_padded)
    if lockbox_payload is not None:
        _check_teacher_vocab_alignment(
            lockbox_payload, valid_vocab, "calib_lockbox", raw_padded=raw_padded
        )
    train_segs = slice_segments(train_payload)
    eval_segs = slice_segments(eval_payload)
    lockbox_segs = slice_segments(lockbox_payload) if lockbox_payload is not None else None
    if lockbox_segs is not None:
        eval_segs = _tag_missing_doc_ids(eval_segs, "sel")
        lockbox_segs = _tag_missing_doc_ids(lockbox_segs, "lockbox")
    rollout_segs = []
    if args.rollout_targets:
        if not os.path.exists(args.rollout_targets):
            raise FileNotFoundError(f"rollout targets file not found: {args.rollout_targets}")
        rollout_payload = torch.load(args.rollout_targets, map_location="cpu", weights_only=True)
        _check_teacher_vocab_alignment(
            rollout_payload, valid_vocab, "rollout_targets", raw_padded=raw_padded
        )
        rollout_segs = slice_segments(rollout_payload)
        train_segs = train_segs + rollout_segs
    else:
        log("rollout targets not provided; training golden only")
    log(
        f"train segs={len(train_segs)} ({sum(len(s['input_ids']) for s in train_segs)} tok, "
        f"{sum(int(s['gen_mask'].sum()) for s in train_segs)} masked), rollouts={len(rollout_segs)}, "
        f"eval segs={len(eval_segs)} ({sum(len(s['input_ids']) for s in eval_segs)} tok)"
        + (
            f", lockbox segs={len(lockbox_segs)} ({sum(len(s['input_ids']) for s in lockbox_segs)} tok)"
            if lockbox_segs is not None
            else ""
        )
    )

    device_vram_gb = resolve_device_vram_gb(device, getattr(args, "device_vram_gb", "auto"))
    cfg = RecoverConfig(
        lr_svh=args.lr_svh,
        lr_norm=args.lr_norm,
        dense_anchor_l2=float(getattr(args, "dense_anchor_l2", 0.0)),
        grad_accum=args.grad_accum,
        lm_head_chunk=args.lm_head_chunk,
        student_topk=int(getattr(args, "student_topk", None) or args.teacher_topk),
        teacher_topk=args.teacher_topk,
        seq_cap=args.seq_len,
        chunk_len=int(getattr(args, "chunk_len", 4096)),
        device_vram_gb=device_vram_gb,
        enable_tbptt=bool(getattr(args, "enable_tbptt", False)),
        warmup_frac=args.warmup_frac,
        grad_clip=args.grad_clip,
        alpha_fallback=tuple(args.alpha_fallback),
    )
    cfg.validate()
    eval_segs = _truncate_eval_segments_27b(eval_segs, int(cfg.seq_cap))
    if lockbox_segs is not None:
        lockbox_segs = _truncate_eval_segments_27b(lockbox_segs, int(cfg.seq_cap))
    log(
        f"stabilized config: lr_svh={cfg.lr_svh} lr_norm={cfg.lr_norm} warmup={cfg.warmup_frac} "
        f"grad_clip={cfg.grad_clip} seq_cap={cfg.seq_cap} chunk_len={cfg.chunk_len} "
        f"vram_budget={cfg.device_vram_gb:.1f}GB steps={args.steps} "
        f"grad_accum={cfg.grad_accum} alphas={cfg.alpha_fallback} device={device} "
        f"valid_vocab={valid_vocab}"
    )

    student, exl3_modules, norm_modules, _svh, _norm = build_student_27b(
        args.hf_dir,
        args.exl3_dir,
        device=device,
        embed_device="cpu",
        trust_remote_code=trust_remote_code,
    )
    expected_recurrent_layers = (
        sum(
            1
            for layer in getattr(getattr(student, "model", None), "layers", [])
            if hasattr(layer, "linear_attn")
        )
        or 48
    )
    if valid_vocab is None and not raw_padded:
        log(
            "legacy payload omits valid_vocab metadata; scoring full vocab "
            "(pass --valid-vocab to mask padded tail)"
        )
    orig_params = snapshot_params(exl3_modules, norm_modules)

    eval_chunk_len = int(cfg.chunk_len) if int(cfg.seq_cap) > int(cfg.chunk_len) else None
    t0 = time.time()
    before = None
    selection_before_docs = None
    lockbox_before_docs = None
    lockbox_before_p999 = None
    if args.eval:
        log("evaluating before recovery")
        before = eval_student_27b(
            student,
            exl3_modules,
            eval_segs,
            device=device,
            chunk_size=args.lm_head_chunk,
            valid_vocab=valid_vocab,
            eval_chunk_len=eval_chunk_len,
        )
        p = before["pooled"]
        log(
            f"before: pooled mean={p['mean']:.5f} median={p['median']:.5f} "
            f"p99.9={p['p99_9']:.5f} max={p['max']:.4f} top1={p.get('top1', 0):.4f}"
        )
        for d, st in before["domains"].items():
            log(
                f"  before {d}: mean={st['mean']:.5f} p99.9={st['p99_9']:.5f} "
                f"max={st['max']:.4f} top1={st['top1']:.4f}"
            )
        atomic_write_text(Path(args.work_dir, "before_eval.json"), json.dumps(before, indent=1))
        if lockbox_segs is not None:
            selection_before_docs, _sel_b_p999 = eval_docs_27b(
                student,
                exl3_modules,
                eval_segs,
                device=device,
                chunk_size=args.lm_head_chunk,
                valid_vocab=valid_vocab,
                eval_chunk_len=eval_chunk_len,
            )
            lockbox_before_docs, lockbox_before_p999 = eval_docs_27b(
                student,
                exl3_modules,
                lockbox_segs,
                device=device,
                chunk_size=args.lm_head_chunk,
                valid_vocab=valid_vocab,
                eval_chunk_len=eval_chunk_len,
            )
            atomic_write_text(
                Path(args.work_dir, "lockbox_before_eval.json"),
                json.dumps(
                    {"docs": lockbox_before_docs, "pooled_p99_9": lockbox_before_p999}, indent=1
                ),
            )
            log(f"lockbox before: docs={len(lockbox_before_docs)} p99.9={lockbox_before_p999:.5f}")

    mid_steps = tuple(int(x) for x in str(args.mid_steps).split(",") if x.strip())
    eval_steps = tuple(int(x) for x in str(args.mid_eval_steps).split(",") if x.strip())

    def mid_eval_fn(step_idx: int):
        return eval_student_27b(
            student,
            exl3_modules,
            eval_segs,
            device=device,
            chunk_size=args.lm_head_chunk,
            valid_vocab=valid_vocab,
            eval_chunk_len=eval_chunk_len,
        )

    history, mid_evals, saved_mid_steps = train_student_27b(
        student,
        exl3_modules,
        norm_modules,
        cfg,
        train_segs,
        args.steps,
        seed=args.seed,
        work_dir=args.work_dir,
        mid_steps=mid_steps,
        eval_fn=mid_eval_fn if args.eval else None,
        eval_steps=eval_steps,
        device=device,
        valid_vocab=valid_vocab,
    )
    peak = round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0
    log(f"training peak VRAM (allocated) {peak} GB")

    trained_params = snapshot_params(exl3_modules, norm_modules)
    atomic_torch_save(trained_params, os.path.join(args.work_dir, "trained_params.pt"))

    after = None
    gate_res = {"passed": False}
    selected_params = trained_params
    alpha_evaluations = []
    candidate_evaluations = []
    if args.eval and before is not None:

        def eval_fn():
            return eval_student_27b(
                student,
                exl3_modules,
                eval_segs,
                device=device,
                chunk_size=args.lm_head_chunk,
                valid_vocab=valid_vocab,
                eval_chunk_len=eval_chunk_len,
            )

        def apply_fn(params):
            apply_params(exl3_modules, norm_modules, params)

        gate_kwargs = {
            "p99_9_tol": args.p99_9_tol,
            "domain_regression_tol": args.domain_regression_tol,
            "require_all_domains_drop": args.require_all_domains_drop,
            "require_top1_nonregress": args.require_top1_nonregress,
            "min_rel_drop": float(getattr(args, "gate_min_rel_drop", 0.0)),
        }
        if args.no_alpha_fallback:
            alphas = (1.0,)
        else:
            alphas = tuple(args.alpha_fallback)
        # Evaluate final step first (full step -> alpha blends); if it fails, fall back to
        # mid checkpoints actually saved during THIS run (never stale files from a prior run).
        candidate_sets = [(f"step{args.steps}", trained_params)]
        for s in sorted(saved_mid_steps, reverse=True):
            if s >= int(args.steps):
                continue
            ckpt_path = os.path.join(args.work_dir, f"trained_params_step{s}.pt")
            if os.path.exists(ckpt_path):
                p_mid = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                p_mid.pop("step", None)
                candidate_sets.append((f"step{s}", p_mid))
        if lockbox_segs is not None:
            selection_candidates = []
            for ckpt_name, ckpt_params in candidate_sets:
                log(f"selection candidate: {ckpt_name}", "onq-gate")
                cur = accept_gate.select_alpha_with_fallback(
                    eval_fn,
                    apply_fn,
                    orig_params,
                    ckpt_params,
                    before,
                    alphas=alphas,
                    gate_kwargs=gate_kwargs,
                    log_fn=lambda m, _c=ckpt_name: log(f"[{_c}] {m}", "onq-gate"),
                )
                cur["checkpoint"] = ckpt_name
                candidate_evaluations.append(
                    {"checkpoint": ckpt_name, "evaluations": cur["evaluations"]}
                )
                apply_fn(cur["selected_params"])
                sel_docs_after, _sel_p999 = eval_docs_27b(
                    student,
                    exl3_modules,
                    eval_segs,
                    device=device,
                    chunk_size=args.lm_head_chunk,
                    valid_vocab=valid_vocab,
                    eval_chunk_len=eval_chunk_len,
                )
                selection_candidates.append(
                    {
                        "label": f"{ckpt_name}@alpha={cur['selected_alpha']}",
                        "checkpoint": ckpt_name,
                        "alpha": cur["selected_alpha"],
                        "params": cur["selected_params"],
                        "after": cur["selected_after"],
                        "selection_gate": cur["gate"],
                        "evaluations": cur["evaluations"],
                        "selection_docs_after": sel_docs_after,
                    }
                )
            lockbox_min_rel_drop = max(float(getattr(args, "gate_min_rel_drop", 0.0)), 0.005)

            def _eval_lockbox_once(cand: dict) -> tuple[list[dict], float]:
                apply_fn(cand["params"])
                return eval_docs_27b(
                    student,
                    exl3_modules,
                    lockbox_segs,
                    device=device,
                    chunk_size=args.lm_head_chunk,
                    valid_vocab=valid_vocab,
                    eval_chunk_len=eval_chunk_len,
                )

            lb_sel = accept_gate.select_winner_then_lockbox(
                selection_candidates,
                selection_before_docs,
                lockbox_before_docs,
                _eval_lockbox_once,
                before_lockbox_p999=lockbox_before_p999,
                lockbox_kwargs={
                    "n_boot": lockbox_resamples,
                    "seed": int(args.seed),
                    "min_rel_drop": lockbox_min_rel_drop,
                    "max_p999_rel_change": float(args.p99_9_tol),
                    "max_domain_point_reg": (
                        0.0 if args.require_all_domains_drop else float(args.domain_regression_tol)
                    ),
                    "require_all_domains_drop": bool(args.require_all_domains_drop),
                },
                max_finalists=1,
            )
            win_idx = int(lb_sel["selected_winner"]["index"])
            winner = selection_candidates[win_idx]
            lb_gate = lb_sel["lockbox_gate"]
            gate_res = dict(winner["selection_gate"])
            combined_passed = bool(winner["selection_gate"].get("passed") and lb_sel["passed"])
            gate_res["passed"] = combined_passed
            gate_res["gate_mode"] = "lockbox_v2"
            gate_res["lockbox_gate"] = lb_gate
            gate_res["lockbox_selection"] = lb_sel
            gate_res["selected_checkpoint"] = winner["checkpoint"]
            gate_res["selected_alpha"] = winner["alpha"]
            selected_params = winner["params"]
            after = winner["after"]
            alpha_evaluations = winner["evaluations"]
            if combined_passed:
                apply_fn(selected_params)
            else:
                apply_fn(orig_params)
            if lb_gate is not None:
                log(
                    f"lockbox gate v2 passed={gate_res['passed']} checkpoint={winner['checkpoint']} "
                    f"alpha={winner['alpha']} pooled_rel_drop={lb_gate['bootstrap']['pooled']['rel_drop']:+.4f} "
                    f"upper_ci={lb_gate['bootstrap']['pooled']['upper_ci']:+.4f} "
                    f"p99.9_rel={lb_gate['p99_9_rel_change']:+.4f}"
                )
            else:
                log(
                    f"lockbox gate v2 passed=False reason={lb_sel.get('reason')} "
                    f"checkpoint={winner['checkpoint']} alpha={winner['alpha']}"
                )
            atomic_torch_save(
                {**selected_params, "alpha": winner["alpha"]},
                os.path.join(args.work_dir, "trained_params_selected.pt"),
            )
        else:
            sel = None
            fallback_sel = None
            for ckpt_name, ckpt_params in candidate_sets:
                log(f"gate candidate: {ckpt_name}", "onq-gate")
                cur = accept_gate.select_alpha_with_fallback(
                    eval_fn,
                    apply_fn,
                    orig_params,
                    ckpt_params,
                    before,
                    alphas=alphas,
                    gate_kwargs=gate_kwargs,
                    log_fn=lambda m, _c=ckpt_name: log(f"[{_c}] {m}", "onq-gate"),
                )
                cur["checkpoint"] = ckpt_name
                candidate_evaluations.append(
                    {"checkpoint": ckpt_name, "evaluations": cur["evaluations"]}
                )
                if fallback_sel is None:
                    fallback_sel = cur
                if cur.get("passed"):
                    sel = cur
                    break
            if sel is None:
                sel = fallback_sel
            gate_res = sel["gate"]
            gate_res["selected_checkpoint"] = sel.get("checkpoint")
            selected_params = sel["selected_params"]
            after = sel["selected_after"]
            log(
                f"accept gate passed={gate_res.get('passed')} checkpoint={sel.get('checkpoint')} "
                f"alpha={sel['selected_alpha']} "
                f"mean_rel_drop={gate_res.get('mean_rel_drop')} "
                f"p99.9={gate_res.get('p99_9_before')}->{gate_res.get('p99_9_after')} "
                f"top1_delta={gate_res.get('top1_delta')} "
                f"all_domains_dropped={gate_res.get('checks', {}).get('all_domains_dropped')}"
            )
            # persist selected alpha params
            atomic_torch_save(
                {**selected_params, "alpha": sel["selected_alpha"]},
                os.path.join(args.work_dir, "trained_params_selected.pt"),
            )
            gate_res["selected_alpha"] = sel["selected_alpha"]
            # Keep per-alpha evaluations at top level: gate_res is also referenced inside each
            # evaluation entry, so nesting sel["evaluations"] under gate_res creates a cycle.
            alpha_evaluations = sel["evaluations"]

    exported = False
    if args.export and args.out_dir and gate_res.get("passed"):
        out_dir_existed = os.path.exists(args.out_dir)
        try:
            export_stock.export_patched_model(
                args.exl3_dir, args.out_dir, exl3_modules, norm_modules
            )
            acct = export_stock.analyze_exl3(args.out_dir)
            log(
                f"exported stock EXL3 -> {args.out_dir} resident={acct['resident_gb_excl_mtp_host_embed']} GB"
            )
            exported = True
            # Free the 27B training student before loading the exported model for verification:
            # keeping both on a 24 GB L4 risks a CUDA OOM that would be misclassified as a bad export.
            del student, exl3_modules, norm_modules, _svh, _norm
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            # verify stock load on GPU (hard invariant: export is invalid if this fails)
            ver = export_stock.verify_stock_load(
                args.out_dir,
                device=device,
                expected_recurrent_layers=expected_recurrent_layers,
                trust_remote_code=trust_remote_code,
                valid_vocab=valid_vocab,
            )
            gate_res["stock_load_verify"] = ver
            log(
                f"stock load verify ok: forward_ok={ver.get('forward_ok')} "
                f"recurrent={ver.get('recurrent_dtype')}"
            )
        except (OSError, RuntimeError, ValueError, KeyError, ImportError, AssertionError) as e:
            log(f"ERROR: export/verify failed: {e}")
            gate_res["stock_load_verify"] = {"error": str(e)}
            gate_res["passed"] = False
            exported = False
            # Never leave a partial/unverified export directory behind; never delete a
            # pre-existing directory (out_dir_existed guards FileExistsError data loss).
            if not out_dir_existed:
                safe_rmtree(args.out_dir, ignore_errors=True)
    elif args.export:
        log("GATE FAILED: not exporting OnQ model; Stage 1 checkpoint retained")
        apply_params(exl3_modules, norm_modules, orig_params)

    stats = {
        "config": {**vars(cfg), "alpha_fallback": list(cfg.alpha_fallback)},
        "args": vars(args),
        "before": before,
        "after": after,
        "mid_evals": mid_evals,
        "gate": gate_res,
        "alpha_evaluations": alpha_evaluations,
        "candidate_evaluations": candidate_evaluations,
        "exported": exported,
        "rejected": not exported,
        "history": history,
        "skipped_nonfinite_steps": sum(1 for r in history if r.get("skipped_nonfinite")),
        "peak_vram_alloc_gb": peak,
        "train_tokens": int(sum(len(s["input_ids"]) for s in train_segs)),
        "train_masked_tokens": int(sum(int(s["gen_mask"].sum()) for s in train_segs)),
        "n_rollouts": len(rollout_segs),
        "rollout_tokens": int(sum(len(s["input_ids"]) for s in rollout_segs)),
        "eval_tokens": int(sum(len(s["input_ids"]) for s in eval_segs)),
        "eval_masked_tokens": int(sum(int(s["gen_mask"].sum()) for s in eval_segs)),
        "sec": round(time.time() - t0, 1),
    }
    out_stats = os.path.join(args.work_dir, "onq_stats.json")
    atomic_write_text(out_stats, json.dumps(stats, indent=1))
    if exported and args.out_dir:
        atomic_write_text(Path(args.out_dir, "onq_stats.json"), json.dumps(stats, indent=1))
    log(
        f"done in {time.time() - t0:.0f}s; exported={exported}; peak VRAM {peak} GB; stats {out_stats}"
    )
    return stats


def main(argv: list[str] | None = None) -> int:
    from pathlib import Path as _P

    from ..adapters import load_prior

    prior_path = _P(__file__).resolve().parents[1] / "priors" / "qwen3_hybrid.json"
    rec_prior = {}
    if prior_path.exists():
        try:
            rec_prior = load_prior(prior_path).get("recovery", {})
        except (OSError, ValueError, KeyError):
            rec_prior = {}
    ap = argparse.ArgumentParser(description="Stabilized frozen-trellis OnQ recovery")
    ap.add_argument("--hf-dir", required=True)
    ap.add_argument("--exl3-dir", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--calib-train", required=True)
    ap.add_argument("--calib-eval", required=True)
    ap.add_argument(
        "--calib-lockbox",
        default=None,
        help="path to untouched lockbox .pt payload for accept_gate.lockbox_gate_v2",
    )
    ap.add_argument("--lockbox-resamples", type=int, default=10000)
    ap.add_argument("--rollout-targets", default=None)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--grad-accum", type=int, default=int(rec_prior.get("grad_accum", 4)))
    ap.add_argument("--lr-svh", type=float, default=float(rec_prior.get("lr_svh", 2.5e-4)))
    ap.add_argument("--lr-norm", type=float, default=float(rec_prior.get("lr_norm", 2.5e-5)))
    ap.add_argument("--warmup-frac", type=float, default=float(rec_prior.get("warmup_frac", 0.08)))
    ap.add_argument("--grad-clip", type=float, default=float(rec_prior.get("grad_clip", 0.5)))
    ap.add_argument("--seq-len", type=int, default=int(rec_prior.get("seq_cap", 4096)))
    ap.add_argument("--chunk-len", type=int, default=int(rec_prior.get("chunk_len", 4096)))
    ap.add_argument(
        "--device-vram-gb",
        type=str,
        default="auto",
        help="GPU VRAM budget in GB for TBPTT chunk planning ('auto' to query CUDA)",
    )
    ap.add_argument("--enable-tbptt", action="store_true", default=False)
    ap.add_argument("--dense-anchor-l2", type=float, default=0.0)
    ap.add_argument("--teacher-topk", type=int, default=int(rec_prior.get("teacher_topk", 64)))
    ap.add_argument("--student-topk", type=int, default=int(rec_prior.get("student_topk", 16)))
    ap.add_argument("--lm-head-chunk", type=int, default=int(rec_prior.get("lm_head_chunk", 256)))
    ap.add_argument("--mid-steps", default="48")
    ap.add_argument("--mid-eval-steps", default="48")
    ap.add_argument(
        "--alpha-fallback",
        type=float,
        nargs="+",
        default=list(rec_prior.get("alpha_fallback", [1.0, 0.75, 0.5])),
    )
    ap.add_argument("--no-alpha-fallback", action="store_true")
    rec_gate = rec_prior.get("gate", {}) if isinstance(rec_prior, dict) else {}
    default_domain_tol = float(rec_gate.get("domain_regression_tol", 0.02))
    default_all_drop = bool(rec_gate.get("require_all_domains_drop", default_domain_tol <= 0.0))
    ap.add_argument("--p99-9-tol", type=float, default=float(rec_gate.get("p99_9_tol", 0.02)))
    ap.add_argument("--domain-regression-tol", type=float, default=default_domain_tol)
    ap.add_argument("--require-all-domains-drop", action="store_true", default=default_all_drop)
    ap.add_argument(
        "--no-require-all-domains-drop", dest="require_all_domains_drop", action="store_false"
    )
    ap.add_argument(
        "--require-top1-nonregress",
        action="store_true",
        default=bool(rec_gate.get("top1_must_not_drop", True)),
    )
    ap.add_argument(
        "--no-require-top1-nonregress", dest="require_top1_nonregress", action="store_false"
    )
    ap.add_argument(
        "--gate-min-rel-drop",
        type=float,
        default=float(rec_gate.get("gate_min_rel_drop", rec_gate.get("min_rel_drop", 0.0))),
        help="minimum relative pooled mean KLD drop required by strict_gate",
    )
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument(
        "--trust-remote-code",
        action="store_true",
        default=False,
        help="allow executing custom tokenizer/model code from hf-dir/exl3-dir (audit repo first)",
    )
    ap.add_argument("--valid-vocab", type=int, default=None)
    ap.add_argument(
        "--raw-padded-vocab",
        action="store_true",
        default=False,
        help="score over all raw padded vocab columns (for challenge score.py parity)",
    )
    ap.add_argument("--no-eval", dest="eval", action="store_false", default=True)
    ap.add_argument("--no-export", dest="export", action="store_false", default=True)
    args = ap.parse_args(argv)
    if args.calib_lockbox is not None and int(args.lockbox_resamples) < 100:
        raise ValueError(
            f"--lockbox-resamples must be >= 100 when --calib-lockbox is set, "
            f"got {args.lockbox_resamples!r}"
        )
    if args.out_dir is None:
        args.out_dir = os.path.join(args.work_dir, "onq_export")
    stats = run_recovery(args)
    if not args.export:
        return 0
    return 0 if stats.get("exported") else 3


if __name__ == "__main__":
    raise SystemExit(main())
