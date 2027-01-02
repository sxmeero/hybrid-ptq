"""Qwen4-35B-A3B stabilized frozen-trellis OnQ recovery (single L4 24 GB).

The student is HF ``Qwen4ExpForCausalLM`` built from the Qwen4 text config on meta,
with every EXL3 linear replaced by the same frozen-trellis ``EXL3LinearModule`` used
by the 27B recovery (trainable ``svh`` + ``suh_mult``), and all RMSNorm / gated norm
weights replaced by FP32 master trainable norms.  Qwen4 route experts are stored in HF
as stacked 3-D tensors; they are replaced by ``Qwen4RoutedExpertsEXL3`` holding one
frozen EXL3 module per expert (gate/up/down) with vectorised top-k routing.  The PLE
n-gram table is the prepared 8-bit stock sidecar, queried through ExLlamaV3's
NGramEmbedding in host RAM; PLE key/value projections and norms are trainable via the
same EXL3/norm wrappers.  Teacher targets are clean Qwen4 unquantized outputs.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - minimal CPU wheel install without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from . import calibrate, export_stock, fp32_state, moe_autograd, onq_trainer, tbptt_cache
from .atomic_io import atomic_torch_save, atomic_write_text, safe_rmtree
from .kld_utils import mask_padded_vocab
from .onq_trainer import (
    BalancedSampler,
    EXL3LinearModule,
    EXL3SVHFunction,
    EXL3UnitLayer,
    RecoverConfig,
    _check_teacher_vocab_alignment,
    _extract_out_cache,
    _model_cache_kwargs,
    _no_grad,
    apply_dense_anchor_l2,
    apply_params,
    chunked_lm_head_dynamic_kl,
    cosine_lr,
    evaluate_domains,
    filter_nonzero_mask_segments,
    make_eval_sets,
    make_optimizer,
    resolve_device_vram_gb,
    slice_segments,
    snapshot_params,
)

_NNModule = nn.Module if nn is not None else object

NGRAM_KEY = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
NGRAM_EOS = 248044


def log(msg: str, prefix: str = "onq4") -> None:
    print(f"[{prefix} {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def hf_to_exl3_key(hf_name: str) -> str:
    if hf_name.startswith("model."):
        return "model.language_model." + hf_name[len("model.") :]
    return hf_name


# ---------------------------------------------------------------------------------------------
# Qwen4 student pieces
# ---------------------------------------------------------------------------------------------


class TrainableRMSNormQ4(_NNModule):
    """Qwen4 RMSNorm: y = norm(x) * (1 + weight), optional grouped hyper-connection norm."""

    def __init__(self, eps: float, weight: torch.Tensor, group_size: int | None = None):
        super().__init__()
        self.eps = float(eps)
        self.group_size = group_size
        self.weight = nn.Parameter(weight.detach().float().clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        if self.group_size is not None:
            xr = xf.reshape(*xf.shape[:-1], -1, int(self.group_size))
            y = xr * torch.rsqrt(xr.pow(2).mean(-1, keepdim=True) + self.eps)
            y = y.flatten(-2)
        else:
            y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        y = y * (1.0 + self.weight)
        return y.type_as(x)


class TrainableRMSNormGatedQ4(_NNModule):
    """Qwen4 GDN gated RMSNorm with configurable gate activation (full FP32 multiply)."""

    def __init__(self, eps: float, weight: torch.Tensor, activation: str = "silu"):
        super().__init__()
        self.eps = float(eps)
        self.activation = str(activation)
        self.weight = nn.Parameter(weight.detach().float().clone())

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.float()
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        gf = gate.float()
        if self.activation in ("silu", "swish"):
            g = F.silu(gf)
        elif self.activation == "sigmoid":
            g = torch.sigmoid(gf)
        else:
            raise ValueError(f"unsupported Qwen4 gate activation {self.activation!r}")
        x = (self.weight.float() * x) * g
        return x.to(input_dtype)


class Qwen4RoutedExpertsEXL3(moe_autograd.RoutedMoEEXL3Bank):
    """Tiled power-of-2 bucketed ``torch.bmm`` MoE bank with exact autograd (B4 fix).

    When ``freeze=True``, routed expert ``.svh`` parameters are frozen WITHOUT wrapping forward
    in ``torch.no_grad()``, so exact ``grad_x`` and ``grad_top_k_weights`` flow through all 40
    MoE layers.  When ``freeze=False``, packed FP32 ``.svh`` masters are updated via
    ``SparseMaskedExpertAdamW`` (hits_e >= N_min).
    """

    def __init__(
        self,
        gates: nn.ModuleList,
        ups: nn.ModuleList,
        downs: nn.ModuleList,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        freeze: bool = False,
        tile_size: int = 128,
        min_bucket: int = 8,
    ):
        super().__init__(
            ups=ups,
            downs=downs,
            gates=gates,
            top_k=top_k,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            activation="swiglu",
            freeze=freeze,
            tile_size=tile_size,
            min_bucket=min_bucket,
        )


class Qwen4NgramEmbeddingEXL3(_NNModule):
    """HF Qwen4 PLE n-gram lookup backed by the prepared 8-bit ExLlamaV3 sidecar."""

    def __init__(
        self,
        ng,
        context_len: int,
        eos_token_id: int,
        heads_per_ngram: int,
        ngram_size: int,
        ple_embed_dim: int,
    ):
        super().__init__()
        self.ng = ng
        self.context_len = int(context_len)
        self.eos_token_id = int(eos_token_id)
        self.heads_per_ngram = int(heads_per_ngram)
        self.ngram_size = int(ngram_size)
        self.ple_embed_dim = int(ple_embed_dim)
        self._active_prefix_ids: torch.Tensor | None = None

    def set_prefix_ids(self, prefix_ids: torch.Tensor | None) -> None:
        """Set real trailing token history ``[B, context_len]`` for continuation chunks."""
        self._active_prefix_ids = (
            None if prefix_ids is None else prefix_ids.detach().to("cpu", torch.int64).contiguous()
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        cache=None,
        prefix_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ids = input_ids.to("cpu", torch.int64).contiguous()
        pref = prefix_ids
        if pref is None and cache is not None and hasattr(cache, "get_ple_ngram_prefix_ids"):
            pref = cache.get_ple_ngram_prefix_ids(batch_size=int(ids.shape[0]))
        if pref is None:
            pref = self._active_prefix_ids
        if pref is not None:
            pad = pref.to("cpu", torch.int64).contiguous()
            if pad.dim() == 1:
                pad = pad.unsqueeze(0)
            if int(pad.shape[0]) != int(ids.shape[0]) or int(pad.shape[1]) != self.context_len:
                raise ValueError(
                    f"PLE prefix_ids shape {tuple(pad.shape)} != "
                    f"({int(ids.shape[0])}, {self.context_len})"
                )
        else:
            pad = ids.new_full((ids.shape[0], self.context_len), self.eos_token_id)
        hist = torch.cat([pad, ids], dim=1)
        with torch.no_grad():
            emb = self.ng.forward(hist, {})
        return emb.to(input_ids.device)


def load_text_exl3_tensors(exl3_dir: str) -> dict:
    from safetensors.torch import load_file

    tensors = {}
    for f in sorted(Path(exl3_dir).glob("*.safetensors")):
        if f.name == "ngram_embedding.safetensors":
            continue
        d = load_file(str(f))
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


def _resolve_ngram_params(exl3_dir: str | Path, text_cfg=None) -> dict:
    """Resolve PLE n-gram prefix, dimensions, and EOS token id from model config."""
    raw_cfg: dict = {}
    cfg_path = Path(exl3_dir) / "config.json"
    if cfg_path.is_file():
        try:
            raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw_cfg = {}
    tc = raw_cfg.get("text_config") if isinstance(raw_cfg.get("text_config"), dict) else raw_cfg

    def _get(name: str, default):
        if text_cfg is not None and getattr(text_cfg, name, None) is not None:
            return getattr(text_cfg, name)
        if isinstance(tc, dict) and tc.get(name) is not None:
            return tc[name]
        if isinstance(raw_cfg, dict) and raw_cfg.get(name) is not None:
            return raw_cfg[name]
        return default

    ple_ids = _get("ple_layer_ids", [2])
    layer_idx = (int(ple_ids[0]) - 1) if isinstance(ple_ids, (list, tuple)) and ple_ids else 1
    eos_raw = _get("eos_token_id", NGRAM_EOS)
    if isinstance(eos_raw, (list, tuple)):
        eos_id = int(eos_raw[0]) if eos_raw else NGRAM_EOS
    else:
        eos_id = int(eos_raw)
    return {
        "key": f"model.language_model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding",
        "ngram_size": int(_get("ngram_size", 3)),
        "heads_per_ngram": int(_get("heads_per_ngram", 8)),
        "ple_embed_dim": int(_get("ple_embed_dim", 2048)),
        "eos_token_id": eos_id,
    }


def build_exl3_ngram(exl3_dir: str, device: str = "cuda:0", text_cfg=None):
    from exllamav3 import Config
    from exllamav3.modules.ngram_embedding import NGramEmbedding

    cfg = Config.from_directory(exl3_dir)
    cfg.infer_params.ngram_stream_from_disk = False
    np_cfg = _resolve_ngram_params(exl3_dir, text_cfg=text_cfg)
    ng = NGramEmbedding(
        config=cfg,
        key=np_cfg["key"],
        ngram_size=np_cfg["ngram_size"],
        heads_per_ngram=np_cfg["heads_per_ngram"],
        ple_embed_dim=np_cfg["ple_embed_dim"],
        eos_token_id=np_cfg["eos_token_id"],
        stream_from_disk=False,
    )
    with torch.inference_mode():
        ng.load(torch.device(device))
    return cfg, ng


def build_student_qwen4(
    hf_dir: str,
    exl3_dir: str,
    device: str = "cuda:0",
    embed_device: str = "cpu",
    freeze_routed_experts: bool = False,
    e_chunk: int = 128,
):
    if isinstance(e_chunk, bool) or int(e_chunk) < 1:
        raise ValueError(f"e_chunk must be an integer >= 1, got {e_chunk!r}")
    e_chunk_i = int(e_chunk)
    from exllamav3 import Config
    from exllamav3.modules.quant.exl3 import LinearEXL3 as InnerEXL3
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpForCausalLM,
        Qwen4ExpTextRMSNorm,
        Qwen4ExpTextRMSNormGated,
        Qwen4ExpTextRotaryEmbedding,
    )

    t0 = time.time()
    raw_cfg = json.loads((Path(hf_dir) / "config.json").read_text(encoding="utf-8"))
    tc = raw_cfg.get("text_config", raw_cfg)
    cfg = Qwen4ExpTextConfig(**tc)
    with torch.device("meta"):
        student = Qwen4ExpForCausalLM(cfg)
    log(
        f"built meta Qwen4 text model {type(student).__name__}: layers={len(student.model.layers)} "
        f"hidden={cfg.hidden_size} experts={cfg.num_experts} ple={cfg.ple_layer_ids}"
    )
    tensors = load_text_exl3_tensors(exl3_dir)
    exl3_cfg = Config.from_directory(exl3_dir)
    log(f"loaded EXL3 text tensors: {len(tensors)} keys ({time.time() - t0:.1f}s)")

    exl3_modules: dict[str, EXL3LinearModule] = {}

    def set_module(name: str, new_mod: nn.Module) -> None:
        if "." in name:
            parent_name, attr = name.rsplit(".", 1)
            setattr(student.get_submodule(parent_name), attr, new_mod)
        else:
            setattr(student, name, new_mod)

    def make_exl3(key: str, _tensors=tensors) -> EXL3LinearModule:
        suh = _tensors.pop(key + ".suh").to(device)
        svh = _tensors.pop(key + ".svh").to(device)
        trellis = _tensors.pop(key + ".trellis").to(device)
        mcg = _tensors.pop(key + ".mcg", None)
        mul1 = _tensors.pop(key + ".mul1", None)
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
        return new_mod

    # 1) Replace all HF nn.Linear that have EXL3 tensors (attention, GDN, QSA indexer,
    #    shared expert, PLE key/value projections, lm_head).
    for name, module in list(student.named_modules()):
        if isinstance(module, nn.Linear):
            key = hf_to_exl3_key(name)
            if key + ".trellis" not in tensors:
                continue
            new_mod = make_exl3(key)
            set_module(name, new_mod)
            exl3_modules[key] = new_mod

    # 2) Replace stacked HF routed experts with per-expert EXL3 bank.
    for li in range(cfg.num_hidden_layers):
        gates = nn.ModuleList()
        ups = nn.ModuleList()
        downs = nn.ModuleList()
        base = f"model.language_model.layers.{li}.mlp.experts"
        for e in range(int(cfg.num_experts)):
            for kind, lst in (("gate_proj", gates), ("up_proj", ups), ("down_proj", downs)):
                key = f"{base}.{e}.{kind}"
                if key + ".trellis" not in tensors:
                    raise KeyError(f"missing routed expert EXL3 tensor {key}")
                m = make_exl3(key)
                lst.append(m)
                exl3_modules[key] = m
        student.model.layers[li].mlp.experts = Qwen4RoutedExpertsEXL3(
            gates,
            ups,
            downs,
            top_k=int(cfg.num_experts_per_tok),
            hidden_size=int(cfg.hidden_size),
            intermediate_size=int(cfg.moe_intermediate_size),
            freeze=freeze_routed_experts,
            tile_size=e_chunk_i,
        )
        if (li + 1) % 10 == 0:
            log(
                f"routed experts replaced: {li + 1}/{cfg.num_hidden_layers} layers "
                f"({len(exl3_modules)} EXL3 modules total)"
            )

    # 3) Replace PLE n-gram embedding parameter with the prepared stock sidecar.
    ngram_holder = {}
    for li in range(cfg.num_hidden_layers):
        ple = getattr(student.model.layers[li], "ple", None)
        if ple is None:
            continue
        old_emb = ple.ple_embedding
        if not ngram_holder:
            ncfg, ng = build_exl3_ngram(exl3_dir, device=device, text_cfg=cfg)
            ngram_holder["cfg"] = ncfg
            ngram_holder["ng"] = ng
            log(f"loaded prepared 8-bit PLE n-gram sidecar in host RAM: mode={ng.mode}")
        wrapper = Qwen4NgramEmbeddingEXL3(
            ngram_holder["ng"],
            context_len=int(old_emb.context_len),
            eos_token_id=int(old_emb.eos_token_id),
            heads_per_ngram=int(old_emb.heads_per_ngram),
            ngram_size=int(old_emb.ngram_size),
            ple_embed_dim=int(cfg.ple_embed_dim),
        )
        ple.ple_embedding = wrapper

    # 4) Replace all norm modules with FP32-master trainable norms.
    norm_modules: dict[str, nn.Module] = {}
    for name, module in list(student.named_modules()):
        t = type(module)
        if t is Qwen4ExpTextRMSNorm:
            key = hf_to_exl3_key(name) + ".weight"
            if key not in tensors:
                raise KeyError(f"missing norm tensor {key}")
            w = tensors.pop(key)
            new_norm = TrainableRMSNormQ4(
                getattr(module, "eps", 1e-6), w, getattr(module, "group_size", None)
            )
            new_norm.to(device)
            set_module(name, new_norm)
            norm_modules[key] = new_norm
        elif t is Qwen4ExpTextRMSNormGated:
            key = hf_to_exl3_key(name) + ".weight"
            if key not in tensors:
                raise KeyError(f"missing gated norm tensor {key}")
            w = tensors.pop(key)
            eps = getattr(module, "variance_epsilon", getattr(module, "eps", 1e-6))
            new_norm = TrainableRMSNormGatedQ4(eps, w, getattr(module, "activation", "silu"))
            new_norm.to(device)
            set_module(name, new_norm)
            norm_modules[key] = new_norm

    # 5) Materialize remaining frozen FP16/FP32 guards, embeddings and norms-free params.
    materialize_nonquant(student, tensors, device=device, embed_device=embed_device)
    rot = Qwen4ExpTextRotaryEmbedding(student.model.config)
    student.model.rotary_emb = rot.to(device)
    meta_left = [n for n, p in student.named_parameters() if p.device.type == "meta"]
    buf_left = [
        n for n, b in student.named_buffers() if b.device.type == "meta" and b.is_floating_point()
    ]
    if meta_left:
        raise RuntimeError(f"meta parameters left after materialization: {meta_left[:10]}")
    if buf_left:
        raise RuntimeError(f"meta buffers left after materialization: {buf_left[:10]}")
    gdn_info = fp32_state.patch_hf_gdn_fp32(student)
    student.config.use_cache = False
    for p in student.parameters():
        p.requires_grad_(False)
    svh_params, norm_params = [], []
    routed_banks: list[Qwen4RoutedExpertsEXL3] = [
        m for m in student.modules() if isinstance(m, Qwen4RoutedExpertsEXL3)
    ]
    n_routed_frozen = 0
    for key, m in exl3_modules.items():
        if ".mlp.experts." in key:
            # Routed experts never enter dense AdamW; packed .svh masters are trained
            # exclusively by SparseMaskedExpertAdamW when freeze_routed_experts=False.
            m.svh.requires_grad_(False)
            m.suh_mult.requires_grad_(False)
            if freeze_routed_experts:
                n_routed_frozen += 1
            continue
        m.svh.requires_grad_(True)
        m.suh_mult.requires_grad_(True)
        svh_params.extend([m.svh, m.suh_mult])
    for bank in routed_banks:
        req = not freeze_routed_experts
        if bank.svh_gate is not None:
            bank.svh_gate.requires_grad_(req)
        bank.svh_up.requires_grad_(req)
        bank.svh_down.requires_grad_(req)
    student._routed_banks = routed_banks
    for m in norm_modules.values():
        m.weight.requires_grad_(True)
        norm_params.append(m.weight)
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    n_svh = sum(p.numel() for p in svh_params)
    n_norm = sum(p.numel() for p in norm_params)
    emb = student.model.embed_tokens.weight
    log(
        f"student built in {time.time() - t0:.1f}s: {len(exl3_modules)} EXL3 linears "
        f"({n_svh} svh+suh_mult params), {len(norm_modules)} norms ({n_norm} params), "
        f"freeze_routed_experts={freeze_routed_experts} (frozen {n_routed_frozen} routed linears), "
        f"embed {tuple(emb.shape)} {emb.dtype} on {emb.device}, gdn={gdn_info}; "
        f"unused tensors left={len([k for k in tensors if k.endswith(('.weight', '.suh', '.svh'))])}"
    )
    if ngram_holder:
        # keep ExLlamaV3 config alive with the ngram wrapper
        student._ngram_cfg = ngram_holder["cfg"]
    del tensors
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return student, exl3_modules, norm_modules, svh_params, norm_params


def sync_all_routed_svh_to_experts(student) -> int:
    """Copy packed FP32 master ``.svh`` from every MoE bank back to individual EXL3 modules."""
    n = 0
    for m in student.modules():
        if isinstance(m, Qwen4RoutedExpertsEXL3):
            m.sync_svh_to_experts()
            n += 1
    return n


def sync_all_routed_svh_from_experts(student) -> int:
    """Refresh packed FP32 master ``.svh`` in every MoE bank from individual EXL3 modules."""
    n = 0
    for m in student.modules():
        if isinstance(m, Qwen4RoutedExpertsEXL3):
            m.sync_svh_from_experts()
            n += 1
    return n


def _set_student_ple_prefix(student, prefix_ids: torch.Tensor | None) -> None:
    for m in student.modules():
        if isinstance(m, Qwen4NgramEmbeddingEXL3):
            m.set_prefix_ids(prefix_ids)


def hidden_from_ids_qwen4(
    student,
    ids: torch.Tensor,
    device: str = "cuda:0",
    *,
    prefix_ids: torch.Tensor | None = None,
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
        and prefix_ids is None
        and not torch.is_grad_enabled()
    ):
        cl = int(eval_chunk_len)
        ple_ctx, ple_eos = _resolve_student_ple_meta(student)
        past_kv = None
        chunks_out: list[torch.Tensor] = []
        full_ids = ids.reshape(1, -1)
        for s in range(0, seq_t, cl):
            e = min(s + cl, seq_t)
            c_ids = ids[s:e]
            c_ids_dev = c_ids.to(device).unsqueeze(0)
            x = F.embedding(c_ids.to(emb.weight.device), emb.weight)
            x = x.to(device=device, dtype=torch.float16).unsqueeze(0)
            cache_pos = torch.arange(s, e, dtype=torch.long, device=device)
            ple_pref = tbptt_cache.extract_ple_history(
                full_ids, chunk_start=s, context_len=ple_ctx, eos_token_id=ple_eos
            )
            _set_student_ple_prefix(student, ple_pref)
            try:
                out = student.model(
                    inputs_embeds=x,
                    ple_input_ids=c_ids_dev,
                    **_model_cache_kwargs(student.model, past_kv),
                    cache_position=cache_pos,
                    use_cache=True,
                )
            finally:
                _set_student_ple_prefix(student, None)
            past_kv = _extract_out_cache(out)
            if past_kv is not None:
                fp32_state.cast_recurrent_to_fp32(past_kv)
            chunks_out.append(out.last_hidden_state[0])
            del x, c_ids_dev, out
        del past_kv
        return torch.cat(chunks_out, dim=0)
    x = F.embedding(ids.to(emb.weight.device), emb.weight)
    x = x.to(device=device, dtype=torch.float16).unsqueeze(0)
    ids_dev = ids.to(device).unsqueeze(0)
    _set_student_ple_prefix(student, prefix_ids)
    try:
        out = student.model(inputs_embeds=x, ple_input_ids=ids_dev, use_cache=False)
        return out.last_hidden_state[0]
    finally:
        _set_student_ple_prefix(student, None)


def _resolve_student_ple_meta(student) -> tuple[int, int]:
    for m in student.modules():
        if isinstance(m, Qwen4NgramEmbeddingEXL3):
            return int(m.context_len), int(m.eos_token_id)
    return 2, int(NGRAM_EOS)


def plan_qwen4_tbptt_chunks(
    ids: torch.Tensor,
    *,
    chunk_len: int = 4096,
    prefix_no_grad_len: int = 0,
    ple_context_len: int = 2,
    eos_token_id: int = NGRAM_EOS,
    indexer_compress_ratio: int = 4,
    device_vram_gb: float = 24.0,
) -> list[dict]:
    """Plan QSA-aligned (``% 4 == 0``) TBPTT chunks with real PLE n-gram prefix history."""
    full_ids = ids.reshape(1, -1) if ids.dim() == 1 else ids
    chunks = tbptt_cache.plan_tbptt_chunks(
        int(full_ids.shape[-1]),
        chunk_len=int(chunk_len),
        prefix_no_grad_len=int(prefix_no_grad_len),
        device_vram_gb=float(device_vram_gb),
        indexer_compress_ratio=int(indexer_compress_ratio),
    )
    for ch in chunks:
        ch["ple_prefix_ids"] = tbptt_cache.extract_ple_history(
            full_ids,
            chunk_start=int(ch["start"]),
            context_len=int(ple_context_len),
            eos_token_id=int(eos_token_id),
        )
    return chunks


@_no_grad
def eval_docs_qwen4(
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
        return hidden_from_ids_qwen4(student, ids, device=device, eval_chunk_len=eval_chunk_len)

    def project_fn(h_chunk):
        h_scaled = h_chunk * lm_head.suh_mult.to(h_chunk.dtype)
        return EXL3SVHFunction.apply(h_scaled, lm_head.unit_layer, lm_head.svh)

    lm_head.unit_layer.cache_weight(True)
    try:
        return onq_trainer.evaluate_docs_from_hidden(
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
def eval_student_qwen4(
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
        return hidden_from_ids_qwen4(student, ids, device=device, eval_chunk_len=eval_chunk_len)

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


def _train_segment_qwen4(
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
    expert_opts=(),
    step_hits: list[torch.Tensor] | None = None,
    enable_tbptt: bool | None = None,
) -> dict:
    """Run one Qwen4 segment (single-chunk or 5-state chunked TBPTT) and accumulate grads."""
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
    ratio = 4
    if int(prefix_no_grad_len) >= seq_t:
        eff_prefix = (max(0, seq_t - 1) // ratio) * ratio
    else:
        eff_prefix = int(prefix_no_grad_len)
    use_single_chunk = (enable_tbptt is False and eff_prefix == 0) or (
        eff_prefix == 0 and seq_t <= int(chunk_len)
    )
    if use_single_chunk:
        if int(gm.bool().sum().item()) == 0:
            raise ValueError("segment has 0 masked tokens after truncation")
        hidden = hidden_from_ids_qwen4(student, ids.to(device), device=device)
        if step_hits is not None:
            for bi, (bank, _e_opt) in enumerate(expert_opts):
                step_hits[bi].add_(bank.last_expert_hits.to(device=device))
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

    ple_ctx, ple_eos = _resolve_student_ple_meta(student)
    chunks = plan_qwen4_tbptt_chunks(
        ids,
        chunk_len=int(chunk_len),
        prefix_no_grad_len=eff_prefix,
        ple_context_len=ple_ctx,
        eos_token_id=ple_eos,
        indexer_compress_ratio=ratio,
        device_vram_gb=float(device_vram_gb),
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
        c_ids_dev = c_ids.to(device).unsqueeze(0)
        x = F.embedding(c_ids.to(emb.weight.device), emb.weight)
        x = x.to(device=device, dtype=torch.float16).unsqueeze(0)
        cache_pos = torch.arange(s, e, dtype=torch.long, device=device)
        c_gm = gm[s:e]
        c_cnt = int(c_gm.bool().sum().item())
        _set_student_ple_prefix(student, ch["ple_prefix_ids"])
        try:
            if not ch["requires_grad"] or c_cnt == 0:
                was_training = student.training
                student.eval()
                try:
                    with torch.no_grad():
                        out = student.model(
                            inputs_embeds=x,
                            ple_input_ids=c_ids_dev,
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
                                trailing_input_ids=ids[:e],
                                ple_context_len=ple_ctx,
                                indexer_compress_ratio=ratio,
                            )
                finally:
                    student.train(was_training)
                del x, c_ids_dev, out
                continue

            if e >= seq_t and past_kv is not None:
                past_kv = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            chunk_cache = None
            if snapshot is not None:
                chunk_cache = tbptt_cache.SnapshotHybridCache(
                    snapshot.clone_detached(),
                    chunk_len=e - s,
                    enforce_qsa_alignment=True,
                    allow_unaligned_final_chunk=(e >= seq_t),
                )
            with tbptt_cache.allow_snapshot_cache_with_checkpointing(student):
                out = student.model(
                    inputs_embeds=x,
                    ple_input_ids=c_ids_dev,
                    **_model_cache_kwargs(student.model, chunk_cache),
                    cache_position=cache_pos,
                    use_cache=False,
                )
            hidden = out.last_hidden_state[0]
            if step_hits is not None:
                for bi, (bank, _e_opt) in enumerate(expert_opts):
                    step_hits[bi].add_(bank.last_expert_hits.to(device=device))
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
            if e < seq_t:
                was_training = student.training
                student.eval()
                try:
                    with torch.no_grad():
                        x_ng = F.embedding(c_ids.to(emb.weight.device), emb.weight)
                        x_ng = x_ng.to(device=device, dtype=torch.float16).unsqueeze(0)
                        out_ng = student.model(
                            inputs_embeds=x_ng,
                            ple_input_ids=c_ids_dev,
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
                                trailing_input_ids=ids[:e],
                                ple_context_len=ple_ctx,
                                indexer_compress_ratio=ratio,
                            )
                finally:
                    student.train(was_training)
                del x_ng, out_ng
            del c_ids_dev
        finally:
            _set_student_ple_prefix(student, None)

    return {
        "loss_mean": total_loss_num / max(total_cnt, 1),
        "kl_mean": total_kl_num / max(total_cnt, 1),
        "count": total_cnt,
    }


def train_student_qwen4(
    student,
    exl3_modules,
    norm_modules,
    svh_params,
    norm_params,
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
    lr_expert_svh: float = 1e-4,
    expert_min_hits: int = 64,
    expert_anchor_l2: float = 1e-2,
) -> tuple[list, dict, list[int]]:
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
    opt = make_optimizer(svh_params, norm_params, cfg)
    dense_anchors = (
        [p.detach().float().cpu().clone() for p in svh_params]
        if float(cfg.dense_anchor_l2) > 0.0
        else []
    )
    routed_banks: list[Qwen4RoutedExpertsEXL3] = [
        m for m in student.modules() if isinstance(m, Qwen4RoutedExpertsEXL3) and not m.freeze
    ]
    expert_opts: list[tuple[Qwen4RoutedExpertsEXL3, moe_autograd.SparseMaskedExpertAdamW]] = []
    for bank in routed_banks:
        specs = []
        if bank.svh_gate is not None and bank.svh_gate.requires_grad:
            specs.append({"param": bank.svh_gate, "role": "gate", "activation": "swiglu"})
        if bank.svh_up.requires_grad:
            specs.append({"param": bank.svh_up, "role": "up", "activation": "swiglu"})
        if bank.svh_down.requires_grad:
            specs.append({"param": bank.svh_down, "role": "down", "activation": "swiglu"})
        if specs:
            expert_opts.append(
                (
                    bank,
                    moe_autograd.SparseMaskedExpertAdamW(
                        specs,
                        lr=float(lr_expert_svh),
                        betas=cfg.betas,
                        anchor_l2=float(expert_anchor_l2),
                        min_hits=int(expert_min_hits),
                    ),
                )
            )
    dense_trainable = list(svh_params) + list(norm_params)
    student.train()
    history = []
    mid_evals = {}
    saved_mid_steps: list[int] = []
    mid_steps = set(int(x) for x in mid_steps)
    eval_steps = set(int(x) for x in eval_steps)
    skipped_nonfinite_steps = 0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for step in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        for _bank, e_opt in expert_opts:
            e_opt.zero_grad(set_to_none=True)
        lr_scale = cosine_lr(step, steps, 1.0, cfg.warmup_frac)
        for g in opt.param_groups:
            base = cfg.lr_svh if g.get("name") == "svh" else cfg.lr_norm
            g["lr"] = base * lr_scale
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
            if step_cap <= step_chunk:
                step_prefix = 0
            else:
                step_prefix = (min(raw_prefix, max(0, step_cap - step_chunk)) // 4) * 4
        else:
            step_cap = int(cfg.seq_cap)
            step_chunk = int(cfg.chunk_len)
            step_prefix = 0
        step_loss_num = step_kl_num = 0.0
        step_cnt = 0
        step_hits: list[torch.Tensor] = [
            torch.zeros(b.num_experts, dtype=torch.int64, device=device) for b, _ in expert_opts
        ]
        step_segs, step_total_masked = onq_trainer._draw_step_segments(
            sampler,
            int(cfg.grad_accum),
            step_cap,
            step_chunk,
            step_prefix,
            align_prefix_ratio=4,
        )
        for seg, eff_prefix, _seg_masked in step_segs:
            metrics = _train_segment_qwen4(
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
                expert_opts=expert_opts,
                step_hits=step_hits,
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
        import math as _math

        loss_ok = _math.isfinite(float(mean_step_loss))
        dense_grads_ok = all(
            torch.isfinite(p.grad).all().item() for p in dense_trainable if p.grad is not None
        )
        expert_grads_ok = all(
            e_opt.has_finite_active_grads(step_hits[bi])
            for bi, (_bank, e_opt) in enumerate(expert_opts)
        )
        gn_val = float("nan")
        stepped = False
        active_experts_total = 0
        if loss_ok and dense_grads_ok:
            gn = torch.nn.utils.clip_grad_norm_(dense_trainable, cfg.grad_clip)
            gn_val = float(gn.item() if torch.is_tensor(gn) else gn)
            if _math.isfinite(gn_val) and expert_grads_ok:
                opt.step()
                for bi, (bank, e_opt) in enumerate(expert_opts):
                    er = e_opt.step(step_hits[bi], grad_clip=cfg.grad_clip, lr_scale=lr_scale)
                    active_experts_total += int(er.get("active_experts", 0))
                    bank.sync_svh_to_experts()
                stepped = True
        if not stepped:
            opt.zero_grad(set_to_none=True)
            for _bank, e_opt in expert_opts:
                e_opt.zero_grad(set_to_none=True)
            skipped_nonfinite_steps += 1
            log(
                f"warning: step {step + 1} non-finite loss/grad "
                f"(loss={mean_step_loss}, grad_norm={gn_val}, "
                f"dense_ok={dense_grads_ok}, expert_ok={expert_grads_ok}); "
                f"skipping dense and expert optimizer steps "
                f"(skipped_nonfinite_steps={skipped_nonfinite_steps})"
            )
        rec = {
            "step": step + 1,
            "loss": mean_step_loss,
            "kl": mean_step_kl,
            "count": step_cnt,
            "grad_norm": gn_val,
            "active_routed_experts": active_experts_total,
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


def stock_probe_to_file(
    exl3_dir: str, ids_path: str, out_path: str, device: str = "cuda:0"
) -> None:
    """Run stock ExLlamaV3 on Stage-1 EXL3 and save logits for OnQ forward parity."""
    from exllamav3 import Config, Model

    ids = torch.load(ids_path, map_location="cpu", weights_only=True).long().contiguous()
    old_stream = os.environ.get("EXL3_NGRAM_STREAM")
    os.environ["EXL3_NGRAM_STREAM"] = "0"
    model = None
    try:
        cfg = Config.from_directory(str(exl3_dir))
        cfg.infer_params.ngram_stream_from_disk = False
        model = Model.from_config(cfg)
        with torch.inference_mode():
            model.load(device)
            out = model.forward(
                ids.unsqueeze(0).to(device),
                {
                    "attn_mode": "flash_attn_nc",
                    "input_ids": ids.unsqueeze(0).to(device),
                },
            )
        if out.dim() == 3:
            out = out[0]
        logits = out.detach().float().cpu().contiguous()
        atomic_torch_save({"ids": ids, "logits": logits, "shape": tuple(logits.shape)}, out_path)
        log(f"stock probe logits saved: shape={tuple(logits.shape)}")
    finally:
        if old_stream is None:
            os.environ.pop("EXL3_NGRAM_STREAM", None)
        else:
            os.environ["EXL3_NGRAM_STREAM"] = old_stream
        if model is not None:
            del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def parity_check_student_qwen4(
    student,
    exl3_modules,
    probe_ids: torch.Tensor,
    stock_logits: torch.Tensor,
    work_dir: str | None = None,
    device: str = "cuda:0",
    chunk_rows: int = 32,
    min_top1: float = 0.95,
    max_abs_tol: float = 5.0,
    max_logp_mae: float = 0.03,
    valid_vocab: int | None = None,
) -> dict:
    """Mandatory 1-segment logit parity between HF student and stock ExLlamaV3 Stage 1."""
    lm_head = exl3_modules["lm_head"]
    was_training = student.training
    student.eval()
    probe_ids = probe_ids.long().cpu()
    stock_logits = stock_logits.float()
    T = int(probe_ids.numel())
    vocab_size = int(
        getattr(lm_head.unit_layer, "out_features", 0)
        or getattr(getattr(student, "config", None), "vocab_size", 0)
        or stock_logits.shape[-1]
    )
    if tuple(stock_logits.shape) != (T, vocab_size):
        raise ValueError(
            f"stock probe logits shape {tuple(stock_logits.shape)} != ({T}, {vocab_size})"
        )
    top_agree = 0
    positions = 0
    max_abs = 0.0
    abs_sum = 0.0
    n_elems = 0
    logp_mae_sum = 0.0
    n_gt1 = n_gt2 = n_gt3 = 0
    with torch.no_grad():
        hidden = hidden_from_ids_qwen4(student, probe_ids, device=device)
        for a in range(0, T, chunk_rows):
            b = min(a + chunk_rows, T)
            h = hidden[a:b].to(device)
            x = h * lm_head.suh_mult.to(h.dtype)
            y = lm_head.unit_layer.forward_unit(x)
            y = y * lm_head.svh.to(y.dtype)
            yf = y.float()
            ref = stock_logits[a:b].to(device).float()
            if not torch.isfinite(yf).all().item():
                raise ValueError(f"student parity logits contain non-finite values at rows {a}:{b}")
            if not torch.isfinite(ref).all().item():
                raise ValueError(
                    f"reference parity logits contain non-finite values at rows {a}:{b}"
                )
            diff = (yf - ref).abs()
            max_abs = max(max_abs, float(diff.max().item()))
            abs_sum += float(diff.sum().item())
            n_elems += int(diff.numel())
            n_gt1 += int((diff > 1.0).sum().item())
            n_gt2 += int((diff > 2.0).sum().item())
            n_gt3 += int((diff > 3.0).sum().item())
            ref_m = mask_padded_vocab(ref, valid_vocab)
            yf_m = mask_padded_vocab(yf, valid_vocab)
            tr = ref_m.argmax(dim=-1)
            ty = yf_m.argmax(dim=-1)
            top_agree += int((tr == ty).sum().item())
            positions += int(tr.numel())
            lpr = torch.log_softmax(ref_m, dim=-1)
            lpy = torch.log_softmax(yf_m, dim=-1)
            logp_mae_sum += float(
                (lpy.gather(1, tr[:, None]) - lpr.gather(1, tr[:, None])).abs().sum().item()
            )
            del h, x, y, yf, ref, ref_m, yf_m, diff, lpr, lpy
    student.train(was_training)
    for name, val, lo, hi in (
        ("min_top1", min_top1, 0.0, 1.0),
        ("max_abs_tol", max_abs_tol, 0.0, None),
        ("max_logp_mae", max_logp_mae, 0.0, None),
    ):
        fv = float(val)
        if not math.isfinite(fv) or fv < lo or (hi is not None and fv > hi):
            raise ValueError(f"parity threshold {name} must be finite in [{lo}, {hi}], got {val!r}")
    res = {
        "positions": int(positions),
        "top1_agree": float(top_agree / max(positions, 1)),
        "max_abs": float(max_abs),
        "mean_abs": float(abs_sum / max(n_elems, 1)),
        "frac_abs_gt_1": float(n_gt1 / max(n_elems, 1)),
        "frac_abs_gt_2": float(n_gt2 / max(n_elems, 1)),
        "frac_abs_gt_3": float(n_gt3 / max(n_elems, 1)),
        "top1_logp_mae": float(logp_mae_sum / max(positions, 1)),
        "thresholds": {
            "min_top1": float(min_top1),
            "max_abs": float(max_abs_tol),
            "max_logp_mae": float(max_logp_mae),
        },
        "passed": bool(
            top_agree / max(positions, 1) >= float(min_top1)
            and max_abs <= float(max_abs_tol)
            and (logp_mae_sum / max(positions, 1)) <= float(max_logp_mae)
        ),
    }
    if work_dir:
        atomic_write_text(Path(work_dir, "parity.json"), json.dumps(res, indent=1))
    log(
        f"forward parity: top1={res['top1_agree']:.4f} max_abs={res['max_abs']:.4f} "
        f"mean_abs={res['mean_abs']:.5f} frac>1={res['frac_abs_gt_1']:.2e} "
        f"frac>2={res['frac_abs_gt_2']:.2e} top1_logp_mae={res['top1_logp_mae']:.5f} "
        f"passed={res['passed']}"
    )
    if not res["passed"]:
        raise RuntimeError(f"Qwen4 OnQ forward parity check failed: {res}")
    return res


def _truncate_eval_segments(eval_segs, seq_cap: int):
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
            f"all eval segments have 0 masked tokens after truncating to seq_cap={seq_cap}"
        )
    return out


def run_recovery_qwen4(args) -> dict:
    from . import eval_suite

    os.makedirs(args.work_dir, exist_ok=True)
    if args.export and args.out_dir and os.path.exists(args.out_dir):
        raise FileExistsError(f"export out_dir already exists: {args.out_dir}")
    device = str(getattr(args, "device", "cuda:0") or "cuda:0")
    trust_remote_code = bool(getattr(args, "trust_remote_code", False))
    raw_padded = bool(getattr(args, "raw_padded_vocab", False))
    # Fail fast before spending hours training if custom tokenizer requires --trust-remote-code.
    if (
        getattr(args, "export", False)
        and getattr(args, "exl3_dir", None)
        and Path(args.exl3_dir).is_dir()
    ):
        eval_suite.load_hf_tokenizer(args.exl3_dir, trust_remote_code=trust_remote_code)
    raw_e_chunk = getattr(args, "e_chunk", 128)
    if isinstance(raw_e_chunk, bool) or int(raw_e_chunk) < 1:
        raise ValueError(f"e_chunk must be an integer >= 1, got {raw_e_chunk!r}")
    e_chunk = int(raw_e_chunk)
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
        eval_segs = onq_trainer._tag_missing_doc_ids(eval_segs, "sel")
        lockbox_segs = onq_trainer._tag_missing_doc_ids(lockbox_segs, "lockbox")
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
    eval_segs = _truncate_eval_segments(eval_segs, int(cfg.seq_cap))
    if lockbox_segs is not None:
        lockbox_segs = onq_trainer._truncate_eval_segments_27b(lockbox_segs, int(cfg.seq_cap))
    log(
        f"stabilized config: lr_svh={cfg.lr_svh} lr_norm={cfg.lr_norm} warmup={cfg.warmup_frac} "
        f"grad_clip={cfg.grad_clip} seq_cap={cfg.seq_cap} chunk_len={cfg.chunk_len} "
        f"vram_budget={cfg.device_vram_gb:.1f}GB e_chunk={e_chunk} "
        f"enable_tbptt={cfg.enable_tbptt} steps={args.steps} "
        f"grad_accum={cfg.grad_accum} alphas={cfg.alpha_fallback} device={device} "
        f"valid_vocab={valid_vocab} eval_tokens_capped="
        f"{sum(len(s['input_ids']) for s in eval_segs)}"
    )

    # Mandatory 1-segment forward parity: stock ExLlamaV3 Stage 1 vs HF EXL3 student.
    # Run the stock forward in a subprocess so its GPU weights and 20.8 GB PLE n-gram RAM
    # are fully released before the student is built.
    probe_tokens = int(getattr(args, "parity_tokens", 256))
    probe_ids = eval_segs[0]["input_ids"][:probe_tokens].long().cpu().contiguous()
    if probe_ids.numel() < 8:
        raise RuntimeError("eval segment too short for OnQ parity probe")
    probe_ids_path = os.path.join(args.work_dir, "parity_probe_ids.pt")
    stock_logits_path = os.path.join(args.work_dir, "parity_stock_logits.pt")
    atomic_torch_save(probe_ids, probe_ids_path)
    log(f"running stock ExLlamaV3 parity probe ({probe_ids.numel()} tokens) in subprocess")
    subprocess.check_call(  # noqa: S603
        [
            sys.executable,
            "-c",
            "import sys; from hybrid_ptq.core.qwen4_onq import stock_probe_to_file; "
            "stock_probe_to_file(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])",
            str(args.exl3_dir),
            probe_ids_path,
            stock_logits_path,
            device,
        ]
    )
    stock_probe = torch.load(stock_logits_path, map_location="cpu", weights_only=True)
    stock_logits = stock_probe["logits"]
    del stock_probe

    student, exl3_modules, norm_modules, svh_params, norm_params = build_student_qwen4(
        args.hf_dir,
        args.exl3_dir,
        device=device,
        embed_device="cpu",
        freeze_routed_experts=bool(getattr(args, "freeze_routed_experts", False)),
        e_chunk=e_chunk,
    )
    expected_recurrent_layers = (
        sum(
            1
            for layer in getattr(getattr(student, "model", None), "layers", [])
            if hasattr(layer, "linear_attn")
        )
        or 30
    )
    parity_res = parity_check_student_qwen4(
        student,
        exl3_modules,
        probe_ids,
        stock_logits,
        work_dir=args.work_dir,
        device=device,
        min_top1=float(getattr(args, "parity_min_top1", 0.95)),
        max_abs_tol=float(getattr(args, "parity_max_abs", 5.0)),
        max_logp_mae=float(getattr(args, "parity_max_logp_mae", 0.03)),
        valid_vocab=valid_vocab,
    )
    del stock_logits
    log(
        f"trainable: {sum(p.numel() for p in svh_params)} svh/suh_mult params, "
        f"{sum(p.numel() for p in norm_params)} norm params"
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
        before = eval_student_qwen4(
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
            selection_before_docs, _sel_b_p999 = eval_docs_qwen4(
                student,
                exl3_modules,
                eval_segs,
                device=device,
                chunk_size=args.lm_head_chunk,
                valid_vocab=valid_vocab,
                eval_chunk_len=eval_chunk_len,
            )
            lockbox_before_docs, lockbox_before_p999 = eval_docs_qwen4(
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
        return eval_student_qwen4(
            student,
            exl3_modules,
            eval_segs,
            device=device,
            chunk_size=args.lm_head_chunk,
            valid_vocab=valid_vocab,
            eval_chunk_len=eval_chunk_len,
        )

    history, mid_evals, saved_mid_steps = train_student_qwen4(
        student,
        exl3_modules,
        norm_modules,
        svh_params,
        norm_params,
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
        lr_expert_svh=float(getattr(args, "lr_expert_svh", 1e-4)),
        expert_min_hits=int(getattr(args, "expert_min_hits", 64)),
        expert_anchor_l2=float(getattr(args, "expert_anchor_l2", 1e-2)),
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
            return eval_student_qwen4(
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
            sync_all_routed_svh_from_experts(student)

        gate_kwargs = {
            "p99_9_tol": args.p99_9_tol,
            "domain_regression_tol": args.domain_regression_tol,
            "require_all_domains_drop": args.require_all_domains_drop,
            "require_top1_nonregress": args.require_top1_nonregress,
            "min_rel_drop": float(getattr(args, "gate_min_rel_drop", 0.0)),
        }
        alphas = (1.0,) if args.no_alpha_fallback else tuple(args.alpha_fallback)
        candidate_sets = [(f"step{args.steps}", trained_params)]
        for s in sorted(saved_mid_steps, reverse=True):
            if s >= int(args.steps):
                continue
            ckpt_path = os.path.join(args.work_dir, f"trained_params_step{s}.pt")
            if os.path.exists(ckpt_path):
                p_mid = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                p_mid.pop("step", None)
                candidate_sets.append((f"step{s}", p_mid))
        from . import accept_gate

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
                sel_docs_after, _sel_p999 = eval_docs_qwen4(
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
                return eval_docs_qwen4(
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
                f"alpha={sel['selected_alpha']} mean_rel_drop={gate_res.get('mean_rel_drop')} "
                f"p99.9={gate_res.get('p99_9_before')}->{gate_res.get('p99_9_after')} "
                f"top1_delta={gate_res.get('top1_delta')} "
                f"all_domains_dropped={gate_res.get('checks', {}).get('all_domains_dropped')}"
            )
            atomic_torch_save(
                {**selected_params, "alpha": sel["selected_alpha"]},
                os.path.join(args.work_dir, "trained_params_selected.pt"),
            )
            gate_res["selected_alpha"] = sel["selected_alpha"]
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
            # Free student/EXL3 modules and PLE n-gram RAM before loading the exported model.
            del student, exl3_modules, norm_modules, svh_params, norm_params
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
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
                f"recurrent={ver.get('recurrent_dtype')} layers={ver.get('recurrent_state_layers')}"
            )
        except (OSError, RuntimeError, ValueError, KeyError, ImportError, AssertionError) as e:
            log(f"ERROR: export/verify failed: {e}")
            gate_res["stock_load_verify"] = {"error": str(e)}
            gate_res["passed"] = False
            exported = False
            if not out_dir_existed:
                safe_rmtree(args.out_dir, ignore_errors=True)
    elif args.export:
        log("GATE FAILED: not exporting OnQ model; Stage 1 checkpoint retained")
        apply_params(exl3_modules, norm_modules, orig_params)
        sync_all_routed_svh_from_experts(student)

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
        "parity": parity_res,
        "freeze_routed_experts": bool(getattr(args, "freeze_routed_experts", False)),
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
    from ..adapters import load_prior

    prior_path = Path(__file__).resolve().parents[1] / "priors" / "qwen4_moe.json"
    rec_prior = {}
    if prior_path.exists():
        try:
            rec_prior = load_prior(prior_path).get("recovery", {})
        except (OSError, ValueError, KeyError):
            rec_prior = {}
    rec_gate = rec_prior.get("gate", {}) if isinstance(rec_prior, dict) else {}
    ap = argparse.ArgumentParser(description="Qwen4 stabilized frozen-trellis OnQ recovery")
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
    ap.add_argument("--grad-accum", type=int, default=int(rec_prior.get("grad_accum", 2)))
    ap.add_argument("--lr-svh", type=float, default=float(rec_prior.get("lr_svh", 2.5e-4)))
    ap.add_argument("--lr-norm", type=float, default=float(rec_prior.get("lr_norm", 2.5e-5)))
    ap.add_argument("--warmup-frac", type=float, default=float(rec_prior.get("warmup_frac", 0.08)))
    ap.add_argument("--grad-clip", type=float, default=float(rec_prior.get("grad_clip", 0.5)))
    ap.add_argument("--seq-len", type=int, default=int(rec_prior.get("seq_cap", 2048)))
    ap.add_argument("--chunk-len", type=int, default=int(rec_prior.get("chunk_len", 4096)))
    ap.add_argument(
        "--device-vram-gb",
        type=str,
        default="auto",
        help="GPU VRAM budget in GB for TBPTT chunk planning ('auto' to query CUDA)",
    )
    ap.add_argument(
        "--e-chunk",
        type=int,
        default=128,
        help="routed expert reconstruction tile size (tile_size >= 1)",
    )
    ap.add_argument("--enable-tbptt", action="store_true", default=False)
    ap.add_argument("--dense-anchor-l2", type=float, default=1e-3)
    ap.add_argument("--lr-expert-svh", type=float, default=1e-4)
    ap.add_argument("--expert-min-hits", type=int, default=64)
    ap.add_argument("--expert-anchor-l2", type=float, default=1e-2)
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
    ap.add_argument(
        "--freeze-routed-experts",
        action="store_true",
        default=False,
        help="freeze routed MoE experts and tune dense trunk/shared/PLE/norms only",
    )
    ap.add_argument("--parity-tokens", type=int, default=256)
    ap.add_argument("--parity-min-top1", type=float, default=0.95)
    ap.add_argument("--parity-max-abs", type=float, default=5.0)
    ap.add_argument("--parity-max-logp-mae", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument(
        "--trust-remote-code",
        action="store_true",
        default=False,
        help="allow executing custom tokenizer code from exl3-dir (audit repo first)",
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
    if int(args.e_chunk) < 1:
        raise ValueError(f"--e-chunk must be >= 1, got {args.e_chunk!r}")
    if args.calib_lockbox is not None and int(args.lockbox_resamples) < 100:
        raise ValueError(
            f"--lockbox-resamples must be >= 100 when --calib-lockbox is set, "
            f"got {args.lockbox_resamples!r}"
        )
    if args.out_dir is None:
        args.out_dir = os.path.join(args.work_dir, "onq_export")
    stats = run_recovery_qwen4(args)
    if not args.export:
        return 0
    return 0 if stats.get("exported") else 3


if __name__ == "__main__":
    raise SystemExit(main())
