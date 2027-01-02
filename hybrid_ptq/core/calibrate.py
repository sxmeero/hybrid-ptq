"""Deterministic calibration lock, 1-file FIFO Hessian streaming, teacher parity, role-swap probe.

Key pieces reused from the proven Phase 3 pipeline:
  * Deterministic forward lock: pinned seeds + deterministic CUDA/PyTorch flags.
  * ``StreamingHessianLoader``: downloads ONE challenge Hessian shard at a time (50.39 GB across
    257 files for Qwen3.8-27B), unpacks the packed upper triangle to a symmetric FP32 Hessian,
    caches only the current layer's unique input Hessians, and deletes each shard immediately.
  * Teacher parity check: BF16 teacher top-k vs reference top-k must satisfy top1 >= 0.95 and
    logp_mae <= 0.015 before training.
  * Quantized-base role-swap KLD probe: loads P1 EXL3 on GPU, degrades one role's linears in one
    sampled layer at a time (K=2.5 -> 2.0 via EXL3 uncalibrated requantization), scores a fixed
    32-doc probe batch, and fits empirical role weights + depth decay into the family prior.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import random
import re
import shutil
import tempfile
import time
from pathlib import Path

from .atomic_io import atomic_save_file, atomic_write_text

REPO_ID = "StillDeadcode/qwen3.8-27b-quant-challenge"
PREFIX = "hessians/calib"

_GENERIC = {
    "mlp.down_proj": "mlp.down_proj.input.safetensors",
    "mlp.gate_proj": "post_attention.input.safetensors",
    "mlp.up_proj": "post_attention.input.safetensors",
    "linear_attn.in_proj_qkv": "input.safetensors",
    "linear_attn.in_proj_z": "input.safetensors",
    "linear_attn.out_proj": "linear_attn.out_proj.input.safetensors",
    "self_attn.q_proj": "input.safetensors",
    "self_attn.k_proj": "input.safetensors",
    "self_attn.v_proj": "input.safetensors",
    "self_attn.o_proj": "self_attn.o_proj.input.safetensors",
}
_LAYER_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.+)$")


def log(msg: str, prefix: str = "calibrate") -> None:
    print(f"[{prefix} {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------
# Deterministic lock + teacher parity
# ---------------------------------------------------------------------------------------------


def set_deterministic(
    seed: int = 1234, cudnn_deterministic: bool = True, allow_tf32: bool = False
) -> dict:
    """Pin seeds and deterministic flags; returns the recorded lock config."""
    import numpy as np
    import torch

    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = bool(cudnn_deterministic)
        torch.backends.cudnn.benchmark = not bool(cudnn_deterministic)
        torch.backends.cudnn.allow_tf32 = bool(allow_tf32)
    import contextlib

    with contextlib.suppress(AttributeError, RuntimeError):
        torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
    with contextlib.suppress(AttributeError, RuntimeError):
        torch.use_deterministic_algorithms(True, warn_only=True)
    return {
        "seed": int(seed),
        "cudnn_deterministic": bool(cudnn_deterministic),
        "allow_tf32": bool(allow_tf32),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }


def verify_teacher_parity(
    teacher_idx,
    teacher_logp,
    ref_idx,
    ref_logp,
    top1_min: float = 0.95,
    logp_mae_max: float = 0.015,
    context: str = "",
) -> dict:
    """Fail loudly unless BF16 teacher matches reference top-1 >= 0.95 and logp MAE <= 0.015."""
    t_idx = teacher_idx.long()
    r_idx = ref_idx.long()
    same = t_idx[:, 0] == r_idx[:, 0]
    top1 = float(same.float().mean().item()) if same.numel() else 0.0
    if same.any():
        t_lp = teacher_logp.float()[same, 0]
        r_lp = ref_logp.float()[same, 0]
        mae = float((t_lp - r_lp).abs().mean().item())
    else:
        mae = float("inf")
    passed = bool(top1 >= float(top1_min) and mae <= float(logp_mae_max))
    rec = {
        "n_positions": int(same.numel()),
        "top1_agree": top1,
        "top1_logp_mae": mae,
        "top1_min": float(top1_min),
        "logp_mae_max": float(logp_mae_max),
        "passed": passed,
        "context": context,
    }
    if not passed:
        raise RuntimeError(f"teacher parity lock failed: {rec}")
    return rec


# ---------------------------------------------------------------------------------------------
# 1-file FIFO Hessian streaming
# ---------------------------------------------------------------------------------------------


def hessian_filename(linear_key: str) -> tuple[object, str]:
    if linear_key == "lm_head":
        return "head", "lm_head.input.safetensors"
    m = _LAYER_RE.match(linear_key)
    if not m:
        raise KeyError(f"no challenge Hessian mapping for linear key {linear_key!r}")
    layer = int(m.group(1))
    suffix = m.group(2)
    if suffix in _GENERIC:
        return layer, f"model.language_model.layers.{layer}.{_GENERIC[suffix]}"
    raise KeyError(f"no challenge Hessian mapping for linear key {linear_key!r} (suffix {suffix})")


def unpack_hessian_upper(t):
    """Reconstruct full symmetric FP32 Hessian from the challenge packed upper triangle."""
    import torch

    t = t.flatten().float()
    numel = int(t.numel())
    k = int((8 * numel + 1) ** 0.5 - 1) // 2
    while k * (k + 1) // 2 < numel:
        k += 1
    while k * (k + 1) // 2 > numel:
        k -= 1
    if k * (k + 1) // 2 != numel:
        raise ValueError(f"packed Hessian size {numel} is not triangular")
    h = torch.zeros((k, k), dtype=torch.float32)
    iu = torch.triu_indices(k, k)
    h[iu[0], iu[1]] = t
    h = h + h.triu(1).T
    return h


class StreamingHessianLoader:
    """1-file FIFO challenge Hessian loader for ExLlamaV3 convert_model.get_H_data."""

    def __init__(self, repo_id: str = REPO_ID, prefix: str = PREFIX, tmp_dir: str | None = None):
        self.repo_id = repo_id
        self.prefix = prefix
        base_dir = os.path.abspath(
            os.path.expanduser(tmp_dir or os.path.join(tempfile.gettempdir(), "hess_stream"))
        )
        os.makedirs(base_dir, exist_ok=True)
        self._owned_tmp_dir = tempfile.mkdtemp(prefix="hybrid_ptq_hess_", dir=base_dir)
        self.tmp_dir = self._owned_tmp_dir
        self.current_layer = object()
        self.cache: dict[str, tuple[object, int, set[str]]] = {}
        self.n_files = 0
        self.bytes_downloaded = 0
        self.peak_cache_files = 0
        self.peak_cache_bytes = 0

    def close(self) -> None:
        self.cache.clear()
        if self._owned_tmp_dir and os.path.isdir(self._owned_tmp_dir):
            shutil.rmtree(self._owned_tmp_dir, ignore_errors=True)

    def clear_layer(self) -> None:
        self.cache.clear()
        gc.collect()
        self._purge_stale()

    def _purge_stale(self) -> None:
        if not self._owned_tmp_dir or not os.path.isdir(self._owned_tmp_dir):
            return
        hess_root = os.path.join(self._owned_tmp_dir, "hessians")
        if os.path.isdir(hess_root):
            for root, _dirs, files in os.walk(hess_root):
                for fn in files:
                    if fn.endswith((".safetensors", ".incomplete", ".lock")):
                        try:
                            os.remove(os.path.join(root, fn))
                        except OSError:
                            pass
        cache_root = os.path.join(self._owned_tmp_dir, ".cache")
        if os.path.isdir(cache_root):
            shutil.rmtree(cache_root, ignore_errors=True)

    def _download(self, filename: str) -> str:
        from huggingface_hub import hf_hub_download

        return hf_hub_download(  # nosec B615
            repo_id=self.repo_id,
            repo_type="dataset",
            filename=f"{self.prefix}/{filename}",
            local_dir=self._owned_tmp_dir,
        )

    def load(self, linear_key: str):
        from safetensors import safe_open

        layer, fname = hessian_filename(linear_key)
        if layer != self.current_layer:
            self.clear_layer()
            self.current_layer = layer
        if fname in self.cache:
            return self.cache[fname]
        t0 = time.time()
        path = self._download(fname)
        size = os.path.getsize(path)
        with safe_open(path, framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            packed = f.get_tensor("hessian_upper")
        try:
            os.remove(path)
        except OSError:
            pass
        k = int(meta["k"])
        rows = int(meta["rows"])
        linears = {x.strip() for x in str(meta["linears"]).split(",") if x.strip()}
        if linear_key not in linears:
            raise ValueError(
                f"{fname}: metadata linears {sorted(linears)} lacks requested {linear_key}"
            )
        h = unpack_hessian_upper(packed)
        del packed
        if h.shape != (k, k):
            raise ValueError(f"{fname}: unpacked {tuple(h.shape)} != metadata k={k}")
        self.cache[fname] = (h, rows, linears)
        self.n_files += 1
        self.bytes_downloaded += size
        self.peak_cache_files = max(self.peak_cache_files, len(self.cache))
        self.peak_cache_bytes = max(
            self.peak_cache_bytes,
            sum(v[0].numel() * v[0].element_size() for v in self.cache.values()),
        )
        log(
            f"streamed {fname} ({size / 1e6:.1f} MB, k={k}, rows={rows}) for {linear_key} "
            f"in {time.time() - t0:.1f}s; layer cache {len(self.cache)} files",
            "stream-hess",
        )
        return self.cache[fname]

    def get_H_data(self, args, linear, capture_H, state):
        if state is not None:
            raise RuntimeError("streaming Hessian loader requires state=None")
        if linear.key.startswith(("mtp.", "model.visual.", "visual.")):
            return linear.init_H_data(False), None
        h, rows, _linears = self.load(linear.key)
        if h.shape[0] != linear.in_features:
            raise ValueError(
                f"{linear.key}: Hessian k={h.shape[0]} != linear.in_features={linear.in_features}"
            )
        hd = linear.init_H_data(False)
        hd["H"] = h.clone()
        hd["H_swap_device"] = linear.device
        hd["packed"] = False
        hd["n"] = h.shape[0]
        hd["first_key"] = linear.key
        hd["count"] = rows
        hd["num_total"] = rows
        hd["device"] = linear.device
        return hd, None


# ---------------------------------------------------------------------------------------------
# Quantized-base role-swap KLD probe
# ---------------------------------------------------------------------------------------------


def _iter_linears(model):
    """Yield (block, Linear) from a loaded ExLlamaV3 model."""
    from exllamav3.modules import Linear

    for block in model.modules:
        try:
            children = list(block)
        except TypeError:
            children = []
        for m in children:
            if isinstance(m, Linear) and getattr(m, "key", ""):
                yield block, m


def _requantize_to(linear, K: float, config, exl3_cfg, quant_args_fn):
    """Re-quantize one loaded Linear to bitrate K with EXL3 uncalibrated RTN; return restore closure."""
    from exllamav3.modules.quant.exl3 import LinearEXL3 as InnerEXL3
    from exllamav3.modules.quant.exl3_lib import quantize as exl3q

    orig_inner = linear.inner
    w_half = orig_inner.get_weight_tensor()  # [in, out] half
    w = w_half.float()
    k_in, n_out = int(w.shape[0]), int(w.shape[1])
    key = linear.key
    h_data = linear.init_H_data(False)  # uncalibrated RTN fallback (outer Linear owns init_H_data)
    qargs = quant_args_fn(linear, K)
    _weight_q, _proxy, out_tensors = exl3q.quantize_exl3(
        w, h_data, qargs, return_weight_q=True, progress_str=None, verbose=False
    )
    bias = getattr(orig_inner, "bias", None)
    out_dtype = getattr(orig_inner, "out_dtype", None)
    new_inner = InnerEXL3(
        exl3_cfg,
        k_in,
        n_out,
        None,
        None,
        None,
        suh=out_tensors.get("suh"),
        svh=out_tensors.get("svh"),
        trellis=out_tensors["trellis"],
        mcg=out_tensors.get("mcg"),
        mul1=out_tensors.get("mul1"),
        bias=bias,
        out_dtype=out_dtype,
        key=key,
    )
    linear.inner = new_inner
    del w, w_half

    def restore():
        linear.inner = orig_inner

    return restore


def run_role_swap_probe(args) -> dict:
    """Fast 24 GB quantized-base role-swap KLD probe + prior fitting.

    For each (role, depth bucket) we requantize that sampled layer's role linears from the
    loaded P1 EXL3 weights (K=2.5) to K=2.0 via EXL3 uncalibrated requantization, score a fixed
    32-doc probe batch, restore the original inner, and record the KLD delta.  Role weights and
    depth slopes are fitted against measured proxy errors (if provided) or the prior base table.
    """
    import torch
    from exllamav3 import Config

    from ..adapters import get_adapter, load_prior
    from . import kld_utils
    from .vram_compiler import load_proxy_errors

    log(f"role-swap probe start: model={args.model_dir}")
    prior_path = (
        Path(args.prior)
        if args.prior
        else (Path(__file__).resolve().parents[1] / "priors" / "qwen3_hybrid.json")
    )
    prior = load_prior(prior_path)
    adapter = get_adapter(name=args.adapter or "qwen3_hybrid")
    proxy = load_proxy_errors(args.proxy_log, adapter=adapter) if args.proxy_log else None

    score_mod = kld_utils.load_score_module(args.score_py)
    ref = score_mod.Reference(args.golden_dir)
    doc_ids = kld_utils.select_probe_docs(
        ref, n_docs=args.n_docs, min_tokens=args.min_tokens, max_tokens=args.max_tokens
    )
    max_tok = max(int(ref.docs[d]["tokens"]) for d in doc_ids)
    max_tokens = kld_utils.round_up_page(max_tok, 256)
    log(
        f"probe docs={len(doc_ids)} max_tokens={max_tok} cache_max={max_tokens} "
        f"kv_bits={args.kv_bits}"
    )

    model_spec = adapter.load_model_spec(args.model_dir)
    n_layers = int(model_spec.n_layers)
    exl3_cfg = Config.from_directory(args.model_dir)
    config, model, cache = kld_utils.load_model_with_cache(
        args.model_dir, max_tokens, kv_bits=args.kv_bits, device=args.device
    )
    lm_head = kld_utils.find_lm_head(model)

    probe_debug_dir = tempfile.mkdtemp(prefix="hybrid_ptq_probe_")
    dev_idx = 0
    dev_str = str(getattr(args, "device", "cuda:0") or "cuda:0").strip()
    if ":" in dev_str:
        tail = dev_str.rsplit(":", 1)[1]
        if tail.isdigit():
            dev_idx = int(tail)
    elif dev_str.isdigit():
        dev_idx = int(dev_str)

    def quant_args_fn(linear, K):
        # Minimal quant_args matching exllamav3 v1.7.6 make_quant_args for uncalibrated RTN:
        # apply_out_scales=None (auto), mul1 codebook, meta placeholder Hessian.
        idx = int(adapter.layer_of(linear.key) or 0)
        k_val = int(K) if float(K).is_integer() else float(K)
        return {
            "seed": idx,
            "K": k_val,
            "devices": [dev_idx],
            "device_ratios": None,
            "apply_out_scales": None,
            "debug_dir": probe_debug_dir,
            "key": linear.key,
            "mul1": True,
            "scaled_hessian": False,
        }

    def score_now(_model=model, _lm_head=lm_head, _cache=cache):
        return kld_utils.score_docs_kld(_model, _lm_head, ref, doc_ids, _cache, device=args.device)

    try:
        base = score_now()
        log(
            f"base KLD mean={base['mean']:.6f} p99.9={base['p99_9']:.4f} "
            f"top1={base['top1_agreement']:.4f} positions={base['positions']} sec={base['sec']}"
        )
        results = {
            "model_dir": args.model_dir,
            "golden_dir": args.golden_dir,
            "proxy_log": args.proxy_log,
            "swap_bits": float(args.swap_bits),
            "doc_ids": doc_ids,
            "n_docs": len(doc_ids),
            "positions": base["positions"],
            "base_kld": base,
            "kv_bits": args.kv_bits,
            "swaps": [],
        }
        linears = list(_iter_linears(model))
        # group linears by (role, layer)
        grouped: dict[tuple[str, int], list] = {}
        for _block, m in linears:
            key = adapter.normalize_key(m.key)
            layer = adapter.layer_of(key)
            role = adapter.role_of(key)
            if layer is None or role not in args.roles:
                continue
            grouped.setdefault((role, int(layer)), []).append(m)

        buckets = {
            "early": (0.08, 0.33),
            "mid": (0.33, 0.66),
            "late": (0.66, 0.94),
        }
        probe_list = []
        pooled = bool(getattr(args, "pooled", False))
        for role in args.roles:
            role_layers = sorted({li for (r, li) in grouped if r == role})
            log(f"role {role}: {len(role_layers)} layers {role_layers[:6]}...")
            picked = []
            for bname, (lo_f, hi_f) in buckets.items():
                cand_layers = sorted(
                    {
                        li
                        for (r, li) in grouped
                        if r == role and lo_f * n_layers <= li < hi_f * n_layers
                    }
                )
                if not cand_layers:
                    continue
                layer = cand_layers[len(cand_layers) // 2]
                if pooled:
                    picked.append(layer)
                else:
                    probe_list.append((role, bname, [layer]))
            if pooled and picked:
                probe_list.append((role, "pooled", picked))
        log(
            f"probe configs: {len(probe_list)} pooled={pooled} "
            f"(roles={args.roles}, probe={probe_list[:6]}...)"
        )

        for pi, (role, bname, layer_list) in enumerate(probe_list):
            layers_here = (
                list(layer_list) if isinstance(layer_list, (list, tuple)) else [layer_list]
            )
            mods = []
            for lh in layers_here:
                mods.extend(grouped.get((role, lh), []))
            if not mods:
                continue
            t0 = time.time()
            restores = []
            proxy_sum = 0.0
            params_sum = 0
            keys = []
            for m in mods:
                key = adapter.normalize_key(m.key)
                params = int(m.inner.in_features) * int(m.inner.out_features)
                err_ref = None
                if proxy and key in proxy:
                    rec = proxy[key]
                    gamma = float(prior.get("proxy_error_prior", {}).get("decay_gamma", 2.0))
                    ref_b = float(prior.get("proxy_error_prior", {}).get("ref_bits", 2.5))
                    err_ref = float(rec["err"]) * (
                        2.0 ** (-gamma * (ref_b - float(rec.get("k", ref_b))))
                    )
                else:
                    err_ref = float(
                        prior.get("proxy_error_prior", {}).get("base_per_role", {}).get(role, 0.01)
                    )
                # DP cost is role_w * depth_m * e_w (not multiplied by params); normalise observed KLD
                # delta by the same proxy-error sum so role_w is directly comparable to the DP cost.
                proxy_sum += err_ref
                params_sum += params
                keys.append(key)
                restores.append(_requantize_to(m, args.swap_bits, config, exl3_cfg, quant_args_fn))
            try:
                import contextlib

                # invalidate any reconstructed weight cache
                for m in mods:
                    if hasattr(m.inner, "cache_weight"):
                        with contextlib.suppress(AttributeError, RuntimeError):
                            m.inner.cache_weight(False)
                ev = score_now()
            finally:
                for r in restores:
                    r()
                for m in mods:
                    if hasattr(m.inner, "cache_weight"):
                        with contextlib.suppress(AttributeError, RuntimeError):
                            m.inner.cache_weight(False)
                torch.cuda.empty_cache()
            delta = float(ev["mean"] - base["mean"])
            rec = {
                "role": role,
                "bucket": bname,
                "layers": layers_here,
                "layer": layers_here[0] if len(layers_here) == 1 else layers_here,
                "keys": keys,
                "params": int(params_sum),
                "proxy_sum": float(proxy_sum),
                "kld_after": ev,
                "delta_kld": delta,
                "delta_per_proxy": delta / max(proxy_sum, 1e-30),
                "delta_per_param": delta / max(params_sum / 1e8, 1e-30),
                "sec": round(time.time() - t0, 1),
            }
            results["swaps"].append(rec)
            log(
                f"probe {pi + 1}/{len(probe_list)} {role} {bname} layers {layers_here}: "
                f"KLD {base['mean']:.6f} -> {ev['mean']:.6f} delta={delta:+.6f} "
                f"({100 * delta / max(base['mean'], 1e-12):+.2f}%) {rec['sec']}s"
            )
    finally:
        shutil.rmtree(probe_debug_dir, ignore_errors=True)
        del lm_head, model, cache, config, exl3_cfg
        gc.collect()
        torch.cuda.empty_cache()

    # ---- fit empirical role weights + depth slope ----
    fit = fit_prior_from_probe(results, prior, n_layers=n_layers)
    results["fit"] = fit
    out_path = Path(args.out)
    atomic_write_text(out_path, json.dumps(results, indent=1))
    log(f"wrote probe results {out_path}")
    if args.update_prior:
        new_prior = apply_fit_to_prior(prior, fit, results)
        atomic_write_text(prior_path, json.dumps(new_prior, indent=2) + "\n")
        log(
            f"updated prior {prior_path}: roles={new_prior['role_weights']} "
            f"depth={new_prior['depth_curve']}"
        )
    return results


def fit_prior_from_probe(results: dict, prior: dict, n_layers: int | None = None) -> dict:
    """Fit empirical role weights (normalized) and depth multiplier curve from probe swaps.

    When the compiler uses family-calibrated proxy errors weighted by parameter count
    (family_calibration=True and params_weight_power=1.0), role weights are fitted from
    per-parameter KLD sensitivity ``delta_kld / (params / 1e8)``.  Using
    ``delta_kld / proxy_sum`` in that mode double-normalises roles whose raw proxy errors are
    tiny (e.g. ssm_gate) and over-funds them.  Otherwise use the legacy per-proxy metric.
    """
    import numpy as np

    swaps = results.get("swaps", [])
    if not swaps:
        raise ValueError("no probe swaps to fit")
    use_param = (
        bool(prior.get("family_calibration"))
        and float(prior.get("params_weight_power", 0.0)) >= 0.99
        and all(float(s.get("params", 0) or 0) > 0 for s in swaps)
    )
    metric_key = "delta_per_param" if use_param else "delta_per_proxy"
    if metric_key not in swaps[0] and use_param:
        # backfill for probe files recorded before delta_per_param existed
        for s in swaps:
            s["delta_per_param"] = float(s["delta_kld"]) / max(float(s["params"]) / 1e8, 1e-30)
    # role sensitivity = median over swaps of the selected sensitivity metric
    role_vals: dict[str, list[float]] = {}
    for s in swaps:
        role_vals.setdefault(s["role"], []).append(float(s[metric_key]))
    role_emp = {r: float(np.median(v)) for r, v in role_vals.items() if np.isfinite(v).any()}
    # positive-only guard; normalize so median empirical weight is 1.0
    pos = [max(v, 1e-12) for v in role_emp.values()]
    med = float(np.median(pos))
    lo, hi = (0.10, 8.0) if use_param else (0.35, 3.0)
    role_w = {r: float(np.clip(v / med, lo, hi)) for r, v in role_emp.items()}
    # depth curve: relative depth sensitivity vs buckets, normalized at mid
    by_b: dict[str, list[float]] = {}
    for s in swaps:
        if s.get("bucket") == "pooled":
            continue
        by_b.setdefault(s["bucket"], []).append(
            float(s[metric_key]) / max(float(np.median(role_vals.get(s["role"], [1e-12]))), 1e-30)
        )
    b_rel = {}
    for b, vals in by_b.items():
        if vals:
            b_rel[b] = float(np.median(vals))
    if "mid" in b_rel and b_rel["mid"] > 0:
        for b in b_rel:
            b_rel[b] = b_rel[b] / b_rel["mid"]
    # map buckets to layer u midpoints from the probe layers
    u_by_b: dict[str, list[float]] = {}
    nl = int(n_layers or results.get("n_layers") or 0)
    if nl <= 1:
        layer_ids = [
            int(s["layer"])
            for s in swaps
            if not isinstance(s.get("layer"), list) and s.get("layer") is not None
        ]
        nl = max(layer_ids) + 1 if layer_ids else 64
    for s in swaps:
        if s.get("bucket") == "pooled" or isinstance(s.get("layer"), list):
            continue
        u_by_b.setdefault(s["bucket"], []).append(float(s["layer"]) / max(nl - 1, 1))
    pts = []
    for b, us in u_by_b.items():
        if b in b_rel and np.isfinite(b_rel[b]) and b_rel[b] > 0:
            pts.append((float(np.mean(us)), float(b_rel[b])))
    pts = sorted(pts)
    slope = 0.0
    if len(pts) >= 2:
        xs = np.array([p[0] for p in pts])
        ys = np.log(np.array([p[1] for p in pts]))
        slope = float(np.polyfit(xs, ys, 1)[0])
    return {
        "role_weights_empirical": role_w,
        "role_vals": role_emp,
        "sensitivity_metric": metric_key,
        "clip_range": [lo, hi],
        "bucket_rel": b_rel,
        "depth_log_slope": slope,
        "depth_points": pts,
        "n_swaps": len(swaps),
    }


def apply_fit_to_prior(prior: dict, fit: dict, results: dict) -> dict:
    """Return updated prior with empirical role weights, depth curve and probe metadata."""
    new = json.loads(json.dumps(prior))
    old_rw = prior.get("role_weights", {})
    new_rw = dict(old_rw)
    for r, w in fit["role_weights_empirical"].items():
        # preserve vocab_out floor role weight; update measured roles directly
        if r in new_rw:
            new_rw[r] = round(float(w), 4)
        else:
            new_rw[r] = round(float(w), 4)
    new["role_weights"] = new_rw
    # depth curve: keep prior edge anchors, replace interior with empirical points scaled so mid=1
    pts = fit.get("depth_points", [])
    if pts:
        knots_u = [0.0]
        mult = [float(prior.get("depth_curve", {}).get("mult", [3.2])[0])]
        for u, rel in pts:
            if 0.02 < u < 0.98:
                knots_u.append(round(float(u), 4))
                mult.append(round(float(rel), 4))
        knots_u.append(1.0)
        mult.append(float(prior.get("depth_curve", {}).get("mult", [2.0])[-1]))
        # dedupe/sort
        pairs = sorted(zip(knots_u, mult, strict=False))
        new["depth_curve"] = {
            "note": "Empirically fitted by quantized-base role-swap KLD probe; edge anchors retained.",
            "knots_u": [p[0] for p in pairs],
            "mult": [p[1] for p in pairs],
            "depth_log_slope": fit.get("depth_log_slope"),
        }
    probe = dict(prior.get("probe", {}))
    probe.update(
        {
            "status": "locked",
            "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "model_dir": results.get("model_dir", probe.get("model_dir")),
            "golden_dir": results.get("golden_dir", probe.get("golden_dir")),
            "proxy_log": results.get("proxy_log", probe.get("proxy_log")),
            "n_docs": results.get("n_docs", probe.get("n_docs")),
            "positions": results.get("positions", probe.get("positions")),
            "base_kld_mean": results.get("base_kld", {}).get("mean", probe.get("base_kld_mean")),
            "swap_bits": results.get("swap_bits", probe.get("swap_bits")),
            "pooled_fit": fit,
            "role_swap_kld": [
                {
                    k: s.get(k)
                    for k in (
                        "role",
                        "bucket",
                        "layer",
                        "delta_kld",
                        "delta_per_proxy",
                        "delta_per_param",
                    )
                }
                for s in results.get("swaps", [])
            ],
        }
    )
    new["probe"] = probe
    return new


# ---------------------------------------------------------------------------------------------
# Multi-length calibration packer (2K baseline + >= 25% appended 4K rows)
# ---------------------------------------------------------------------------------------------


def _validate_and_pad_rows(
    docs: list[list[int]], width: int, pad_token_id: int, label: str
) -> list[list[int]]:
    rows: list[list[int]] = []
    for idx, doc in enumerate(docs):
        if not isinstance(doc, (list, tuple)) or len(doc) == 0:
            raise ValueError(f"{label}[{idx}] must be a non-empty list of token IDs")
        if len(doc) > width:
            raise ValueError(
                f"{label}[{idx}] length {len(doc)} exceeds target width {width}; "
                "refusing silent truncation"
            )
        row: list[int] = []
        for tok in doc:
            if isinstance(tok, bool) or not isinstance(tok, int) or tok < 0:
                raise ValueError(f"{label}[{idx}] contains invalid token id {tok!r}")
            row.append(tok)
        if len(row) < width:
            row.extend([pad_token_id] * (width - len(row)))
        rows.append(row)
    return rows


def build_multilength_cal_data(
    docs_2k: list[list[int]],
    docs_4k: list[list[int]],
    out_path: str | Path,
    min_2k_rows: int = 64,
    min_4k_fraction: float = 0.25,
    col_2k: int = 2048,
    col_4k: int = 4096,
    pad_token_id: int = 0,
) -> dict:
    """Pack >= ``min_2k_rows`` 2K docs with >= ``min_4k_fraction`` 4K docs appended on top.

    Reconciles multi-length calibration requirements without halving 2K topic diversity.
    Saves ``cal_data.safetensors`` atomically alongside a SHA-256 manifest.
    """
    import torch

    if isinstance(min_2k_rows, bool) or int(min_2k_rows) < 1:
        raise ValueError(f"min_2k_rows must be >= 1, got {min_2k_rows!r}")
    if isinstance(min_4k_fraction, bool) or not math.isfinite(float(min_4k_fraction)):
        raise ValueError(f"min_4k_fraction must be finite in (0, 1], got {min_4k_fraction!r}")
    min_f = float(min_4k_fraction)
    if min_f <= 0.0 or min_f > 1.0:
        raise ValueError(f"min_4k_fraction must be in (0, 1], got {min_4k_fraction!r}")
    if int(col_2k) < 1 or int(col_4k) < int(col_2k):
        raise ValueError(f"expected 1 <= col_2k <= col_4k, got col_2k={col_2k}, col_4k={col_4k}")
    if isinstance(pad_token_id, bool) or not isinstance(pad_token_id, int) or pad_token_id < 0:
        raise ValueError(f"pad_token_id must be a non-negative integer, got {pad_token_id!r}")

    n_2k = len(docs_2k)
    n_4k = len(docs_4k)
    n_total = n_2k + n_4k
    if n_2k < int(min_2k_rows):
        raise ValueError(
            f"insufficient 2K calibration diversity: got {n_2k} docs, require >= {int(min_2k_rows)}; "
            "append 4K rows on top of the 2K baseline instead of replacing them"
        )
    frac_4k = float(n_4k) / float(n_total) if n_total > 0 else 0.0
    if frac_4k < min_f - 1e-12:
        raise ValueError(
            f"insufficient 4K calibration fraction: got {n_4k}/{n_total} = {frac_4k:.4f}, "
            f"require >= {min_f:.4f}"
        )

    rows_2k = _validate_and_pad_rows(docs_2k, int(col_2k), pad_token_id, "docs_2k")
    rows_4k = _validate_and_pad_rows(docs_4k, int(col_4k), pad_token_id, "docs_4k")
    raw_lengths = [len(d) for d in docs_2k] + [len(d) for d in docs_4k]
    rows_2k_padded = [r + [pad_token_id] * (int(col_4k) - int(col_2k)) for r in rows_2k]

    cal_data_2k = torch.tensor(rows_2k, dtype=torch.int64).contiguous()
    cal_data_4k = torch.tensor(rows_4k, dtype=torch.int64).contiguous()
    cal_data = torch.tensor(rows_2k_padded + rows_4k, dtype=torch.int64).contiguous()
    lengths = torch.tensor(raw_lengths, dtype=torch.int64).contiguous()

    target = Path(out_path)
    meta = {
        "schema": "multilength_cal_data_v1",
        "n_2k": str(n_2k),
        "n_4k": str(n_4k),
        "n_total": str(n_total),
        "frac_4k": f"{frac_4k:.6f}",
        "col_2k": str(int(col_2k)),
        "col_4k": str(int(col_4k)),
        "pad_token_id": str(pad_token_id),
    }
    atomic_save_file(
        {
            "input_ids": cal_data,
            "cal_data_2k": cal_data_2k,
            "cal_data_4k": cal_data_4k,
            "lengths": lengths,
        },
        target,
        metadata=meta,
    )
    h_file = hashlib.sha256()
    with open(target, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h_file.update(chunk)
    file_sha256 = h_file.hexdigest()
    tensor_sha256 = hashlib.sha256(cal_data.numpy().tobytes()).hexdigest()

    summary = {
        "schema": "multilength_cal_data_v1",
        "out_path": str(target),
        "n_2k": n_2k,
        "n_4k": n_4k,
        "n_total": n_total,
        "frac_4k": round(frac_4k, 6),
        "col_2k": int(col_2k),
        "col_4k": int(col_4k),
        "min_2k_rows": int(min_2k_rows),
        "min_4k_fraction": min_f,
        "pad_token_id": pad_token_id,
        "keys": ["input_ids", "cal_data_2k", "cal_data_4k", "lengths"],
        "sha256": file_sha256,
        "cal_data_sha256": tensor_sha256,
    }
    manifest_path = target.with_suffix(".manifest.json")
    atomic_write_text(manifest_path, json.dumps(summary, indent=1))
    summary["manifest_path"] = str(manifest_path)
    return summary
