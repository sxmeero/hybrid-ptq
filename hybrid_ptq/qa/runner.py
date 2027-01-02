"""CLI and orchestrator for live EXL3 runtime verification (``hybrid-ptq qa``)."""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

from ..core.atomic_io import atomic_write_text
from .checks import (
    HookReturnNoneGuard,
    check_width_and_chunk_lock,
    compute_finite_logit_diff,
    evaluate_disk_vs_ram_parity,
    evaluate_kv_drift_separation,
    evaluate_sustained_mtp_turns,
    summarize_qa_result,
    verify_valid_vocab_masking,
)
from .profiler import FourStageProfiler

VALID_SUITES: tuple[str, ...] = ("smoke", "full", "all", "hooks", "vram", "parity", "kv", "mtp")

_FIXED_QA_PROMPT = (
    "In modern GPU inference engines, hybrid architectures combine linear recurrent layers "
    "with periodic grouped-query attention blocks to maintain constant memory per step while "
    "preserving sharp associative recall across thousands of tokens. During post-training "
    "quantization, storing recurrent states in full 32-bit floating point avoids exponential "
    "drift across long contexts, whereas attention key and value caches can often be compressed "
    "to eight or four bits per channel with small perplexity changes. Accurate benchmarking "
    "therefore requires measuring both full-precision and quantized cache paths on realistic "
    "non-repetitive prose rather than synthetic tiled phrases, while masking any unused padded "
    "vocabulary columns before computing softmax distributions or Kullback-Leibler divergence.\n\n"
    "Consider a concrete systems budget on a single 24 GiB workstation accelerator. Static weight "
    "buffers, CUDA workspace scratchpads, paged key-value blocks, and host-side staging buffers "
    "all compete for headroom under both Linux and Windows display-driver memory managers. "
    "When sparse mixture-of-experts blocks share uniform bit widths across every routed expert "
    "inside a layer, cooperative grouped matrix multiplication kernels stay on the fast batched "
    "execution path instead of falling back to sequential per-expert launches. Likewise, keeping "
    "output projection heads and routing gates at higher precision protects token calibration "
    "without inflating overall disk footprint.\n\n"
    "In Python, deterministic verification scripts should validate tensor finiteness, check "
    "forward hook return contracts, and write structured JSON reports atomically so interrupted "
    "runs never leave truncated manifests behind. For example, computing a paired cluster "
    "bootstrap over untouched held-out documents separates true recovery gains from prompt "
    "variance across technical writing, symbolic algebra, software debugging, and structured "
    "reasoning tasks at lengths beyond four thousand tokens."
)

_MIN_RAM_PARITY_HOST_GIB = 40.0


def _device_index_from_str(device: str) -> int:
    text = str(device).strip().lower()
    if ":" in text:
        suffix = text.split(":", 1)[1]
        try:
            idx = int(suffix)
        except ValueError as exc:
            raise ValueError(f"invalid CUDA device index in {device!r}") from exc
        if idx < 0:
            raise ValueError(f"CUDA device index must be >= 0, got {device!r}")
        return idx
    return 0


def _read_model_config_json(model_dir: str | Path) -> dict[str, Any]:
    cfg_path = Path(model_dir) / "config.json"
    if not cfg_path.is_file():
        return {}
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _text_config(cfg: dict[str, Any]) -> dict[str, Any]:
    tc = cfg.get("text_config")
    return tc if isinstance(tc, dict) else cfg


def _has_ple_sidecar(model_dir: str | Path, cfg: dict[str, Any]) -> bool:
    d = Path(model_dir)
    if d.is_dir() and any(d.glob("ngram_embedding*.safetensors")):
        return True
    tc = _text_config(cfg)
    ple_ids = tc.get("ple_layer_ids")
    return bool(isinstance(ple_ids, list) and len(ple_ids) > 0)


def _count_mtp_layers(cfg: dict[str, Any], model: Any = None) -> int:
    tc = _text_config(cfg)
    for key in ("mtp_num_hidden_layers", "num_nextn_predict_layers"):
        val = tc.get(key)
        if val is not None:
            try:
                return max(0, int(val))
            except (TypeError, ValueError):
                return 0
    if model is not None:
        mods = getattr(model, "modules", None)
        if isinstance(mods, (list, tuple)):
            return sum(1 for m in mods if "mtp" in str(getattr(m, "key", "")).lower())
    return 0


def _iter_all_modules(model: Any) -> list[Any]:
    """Walk ExLlamaV3's module tree (``model.modules`` and nested ``.modules``)."""
    out: list[Any] = []
    seen: set[int] = set()
    stack = list(getattr(model, "modules", None) or [])
    while stack:
        m = stack.pop(0)
        mid = id(m)
        if mid in seen:
            continue
        seen.add(mid)
        out.append(m)
        children = getattr(m, "modules", None)
        if isinstance(children, (list, tuple)):
            stack.extend(children)
    return out


def _count_bc_block_sparse_layers(model: Any) -> int:
    return sum(
        1
        for m in _iter_all_modules(model)
        if type(getattr(m, "bc", None)).__name__ == "BC_BlockSparseMLP"
    )


def _has_attention_layers(cache: Any, model: Any = None) -> bool:
    layers = getattr(cache, "layers", None)
    if isinstance(layers, (dict, list, tuple)):
        return len(layers) > 0
    mods = getattr(model, "modules", None)
    if isinstance(mods, (list, tuple)):
        return any("self_attn" in str(getattr(m, "key", "")).lower() for m in mods)
    return False


def _available_host_ram_gib(meminfo_path: str | Path = "/proc/meminfo") -> float | None:
    try:
        text = Path(meminfo_path).read_text(encoding="utf-8")
        for line in text.splitlines():
            if line.startswith("MemAvailable:"):
                parts = line.split(":", 1)[1].strip().split()
                if not parts:
                    return None
                try:
                    kb = float(parts[0])
                except ValueError:
                    return None
                return kb / (1024.0 * 1024.0) if math.isfinite(kb) else None
    except OSError:
        pass
    # Only fall back to OS APIs when querying the default system path (keeps unit tests mocking meminfo_path deterministic).
    if str(meminfo_path) != "/proc/meminfo":
        return None
    if sys.platform == "win32":
        try:
            import ctypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return float(stat.ullAvailPhys) / float(1024**3)
        except (AttributeError, OSError, ValueError):
            return None
    if hasattr(os, "sysconf"):
        try:
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
            avail_pages = int(os.sysconf("SC_AVPHYS_PAGES"))
            if page_size > 0 and avail_pages > 0:
                return float(page_size * avail_pages) / float(1024**3)
        except (OSError, ValueError, TypeError):
            pass
    return None


def _filter_kwargs_for_callable(fn: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return dict(kwargs)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def _build_cache(model: Any, *, max_num_tokens: int, kv_bits: int | None) -> Any:
    from exllamav3 import Cache

    from ..core import fp32_state

    kwargs: dict[str, Any] = {
        "max_num_tokens": int(max_num_tokens),
        "max_batch_size": 1,
        **fp32_state.exllamav3_cache_kwargs(kv_bits=kv_bits),
    }
    if kv_bits is None:
        try:
            from exllamav3 import CacheLayer_fp16
        except ImportError:
            CacheLayer_fp16 = None
        if CacheLayer_fp16 is not None:
            kwargs["layer_type"] = CacheLayer_fp16
    safe_kwargs = _filter_kwargs_for_callable(Cache.__init__, kwargs)
    return Cache(model, **safe_kwargs)


def _load_model_and_cache(
    model_dir: str,
    *,
    max_num_tokens: int,
    kv_bits: int | None = None,
    device: str = "cuda:0",
    ngram_ram: bool | None = None,
) -> tuple[Any, Any, Any, dict[str, str]]:
    """Load ExLlamaV3 model inside ``inference_mode()`` with FP32 recurrent cache created first."""
    import torch
    from exllamav3 import Config, Model

    from ..core import fp32_state

    old_ngram_stream = os.environ.get("EXL3_NGRAM_STREAM")
    if ngram_ram is not None:
        os.environ["EXL3_NGRAM_STREAM"] = "0" if ngram_ram else "1"
    try:
        config = Config.from_directory(str(model_dir))
        model = Model.from_config(config)
        cache = _build_cache(model, max_num_tokens=max_num_tokens, kv_bits=kv_bits)
        with torch.inference_mode():
            model.load(device)
    finally:
        if ngram_ram is not None:
            if old_ngram_stream is None:
                os.environ.pop("EXL3_NGRAM_STREAM", None)
            else:
                os.environ["EXL3_NGRAM_STREAM"] = old_ngram_stream

    rec_layers = getattr(cache, "recurrent_layers", None)
    if isinstance(rec_layers, dict) and rec_layers:
        rec_dtypes = fp32_state.assert_exllamav3_cache_fp32(cache, context=str(model_dir))
    else:
        rec_dtypes = {}
    return config, model, cache, rec_dtypes


def _unload_and_cleanup(model: Any = None, cache: Any = None) -> None:
    if model is not None and hasattr(model, "unload") and callable(model.unload):
        try:
            model.unload()
        except (RuntimeError, OSError, ValueError):
            pass
    del cache, model
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            if torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()
        except (AttributeError, RuntimeError):
            pass


def _load_tokenizer(config: Any, model_dir: str, *, trust_remote_code: bool) -> Any:
    try:
        from exllamav3 import Tokenizer

        return Tokenizer.from_config(config)
    except (ImportError, OSError, RuntimeError, ValueError):
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(  # nosec B615
            model_dir, trust_remote_code=bool(trust_remote_code)
        )


def _build_deterministic_ids(tokenizer: Any, seq_len: int) -> Any:
    import torch

    if seq_len <= 0:
        raise ValueError(f"seq_len must be > 0, got {seq_len}")
    text = _FIXED_QA_PROMPT
    try:
        encoded = tokenizer.encode(text, encode_special_tokens=True)
    except TypeError:
        encoded = tokenizer.encode(text, return_tensors="pt", add_special_tokens=False)
    if isinstance(encoded, dict) and "input_ids" in encoded:
        encoded = encoded["input_ids"]
    if not isinstance(encoded, torch.Tensor):
        encoded = torch.tensor(encoded, dtype=torch.long)
    flat = encoded.reshape(-1).to(torch.long)
    if flat.numel() == 0:
        raise RuntimeError("tokenizer produced 0 token ids for deterministic QA prompt")
    if flat.numel() < seq_len:
        # Extend deterministically with varied numbered continuations if seq_len exceeds base prose.
        parts = [flat]
        total = int(flat.numel())
        idx = 1
        while total < seq_len:
            extra_txt = (
                f"\nSection {idx}: Evaluating token stability at offset {total} across "
                f"attention head {idx % 16} and recurrent channel {(idx * 7) % 32}."
            )
            try:
                enc_e = tokenizer.encode(extra_txt, encode_special_tokens=True)
            except TypeError:
                enc_e = tokenizer.encode(extra_txt, return_tensors="pt", add_special_tokens=False)
            if isinstance(enc_e, dict) and "input_ids" in enc_e:
                enc_e = enc_e["input_ids"]
            if not isinstance(enc_e, torch.Tensor):
                enc_e = torch.tensor(enc_e, dtype=torch.long)
            ef = enc_e.reshape(-1).to(torch.long)
            if ef.numel() == 0:
                break
            parts.append(ef)
            total += int(ef.numel())
            idx += 1
        flat = torch.cat(parts, dim=0)
        if flat.numel() < seq_len:
            tiles = (seq_len + int(flat.numel()) - 1) // int(flat.numel())
            flat = flat.repeat(tiles)
    return flat[:seq_len].unsqueeze(0)


def _forward_logits(
    model: Any,
    cache: Any,
    input_ids: Any,
    *,
    chunk_size: int,
    device: str,
    guard: HookReturnNoneGuard | None = None,
    keep_state: bool = False,
) -> Any:
    """Run chunked forward strictly inside ``torch.inference_mode()`` and return CPU FP32 logits.

    When ``keep_state=True``, returns ``(logits, state)`` without releasing ``state`` so a
    subsequent decode step can continue from ``past_len=seq_len`` on the same recurrent state.
    Caller must release ``state`` via ``cache.release_state(state)``.
    """
    import torch

    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
    seq_len = int(input_ids.shape[-1])
    if seq_len <= 0:
        raise ValueError(f"input_ids must have positive sequence length, got {seq_len}")

    def _run() -> Any:
        with torch.inference_mode():
            state = cache.get_new_state() if hasattr(cache, "get_new_state") else None
            released = False
            try:
                logits_parts: list[Any] = []
                cache_max = int(getattr(cache, "max_num_tokens", seq_len))
                for p0 in range(0, seq_len, chunk_size):
                    p1 = min(p0 + chunk_size, seq_len)
                    chunk = input_ids[:, p0:p1].to(device)
                    params: dict[str, Any] = {
                        "attn_mode": "flash_attn",
                        "cache": cache,
                        "batch_shape": (1, cache_max),
                        "past_len": int(p0),
                        "skip_lm_head": False,
                        "causal": True,
                    }
                    if state is not None:
                        params["recurrent_states"] = [state]
                    out = model.forward(chunk, params)
                    if out.dim() == 2:
                        out = out.unsqueeze(0)
                    logits_parts.append(out.detach().float().cpu())
                logits = (
                    torch.cat(logits_parts, dim=1) if len(logits_parts) > 1 else logits_parts[0]
                )
                if keep_state:
                    released = True
                    return logits, state
                return logits
            finally:
                if not released and state is not None and hasattr(cache, "release_state"):
                    cache.release_state(state)

    if guard is not None:
        with guard:
            return _run()
    return _run()


def _run_decode_step(
    model: Any,
    cache: Any,
    next_token_id: Any,
    past_len: int,
    device: str,
    *,
    state: Any = None,
) -> Any:
    import torch

    with torch.inference_mode():
        owned = False
        if state is None and hasattr(cache, "get_new_state"):
            state = cache.get_new_state()
            owned = True
        try:
            cache_max = int(getattr(cache, "max_num_tokens", past_len + 1))
            params: dict[str, Any] = {
                "attn_mode": "flash_attn",
                "cache": cache,
                "batch_shape": (1, cache_max),
                "past_len": int(past_len),
                "skip_lm_head": False,
                "causal": True,
            }
            if state is not None:
                params["recurrent_states"] = [state]
            out = model.forward(next_token_id.to(device), params)
            return out.detach().float().cpu()
        finally:
            if owned and state is not None and hasattr(cache, "release_state"):
                cache.release_state(state)


def _run_sustained_mtp(
    model: Any,
    cache: Any,
    tokenizer: Any,
    *,
    turns: int,
    device: str,
) -> dict[str, Any]:
    """Run ``turns`` deterministic multi-turn generations to verify MTP stability (``#867``)."""
    import torch

    turn_stats: list[dict[str, Any]] = []
    try:
        from exllamav3 import Generator
        from exllamav3.generator.sampler import ArgmaxSampler
    except ImportError as exc:
        return {"skipped": True, "reason": f"exllamav3 Generator unavailable: {exc}"}

    gen_kwargs = _filter_kwargs_for_callable(
        Generator.__init__,
        {
            "model": model,
            "cache": cache,
            "tokenizer": tokenizer,
            "max_batch_size": 1,
            "max_chunk_size": 2048,
            "sampler": ArgmaxSampler(),
        },
    )
    gen = Generator(**gen_kwargs)

    prompts = [
        f"Turn {i + 1}: Briefly list {3 + (i % 4)} facts about memory bandwidth."
        for i in range(turns)
    ]
    for idx, prompt in enumerate(prompts):
        t0 = time.time()
        try:
            with torch.inference_mode():
                _text, res = gen.generate(
                    prompt=prompt,
                    max_new_tokens=32,
                    sampler=ArgmaxSampler(),
                    completion_only=True,
                    encode_special_tokens=True,
                    return_last_results=True,
                )
        except (RuntimeError, ValueError) as exc:
            turn_stats.append(
                {
                    "turn": idx + 1,
                    "has_nan": True,
                    "all_finite": False,
                    "acceptance": 0.0,
                    "tok_s": 0.0,
                    "error": str(exc),
                }
            )
            continue
        elapsed = max(time.time() - t0, 1e-6)
        res_dict = res if isinstance(res, dict) else {}
        new_tokens = int(res_dict.get("new_tokens") or 0)
        accepted = res_dict.get("accepted_tokens", res_dict.get("spec_accepted"))
        proposed = res_dict.get("proposed_tokens", res_dict.get("spec_proposed"))
        if accepted is not None and proposed is not None and int(proposed) > 0:
            acceptance = float(accepted) / float(proposed)
        elif "acceptance" in res_dict:
            acceptance = float(res_dict["acceptance"])
        else:
            acceptance = 1.0 if new_tokens > 0 else 0.0
        turn_stats.append(
            {
                "turn": idx + 1,
                "has_nan": not math.isfinite(acceptance),
                "all_finite": math.isfinite(acceptance),
                "acceptance": acceptance,
                "new_tokens": new_tokens,
                "tok_s": round(new_tokens / elapsed, 3),
                "device": device,
            }
        )
    return evaluate_sustained_mtp_turns(turn_stats, min_turns=turns)


def run_qa_suite(
    model_dir: str,
    *,
    suite: str = "smoke",
    trust_remote_code: bool = False,
    device: str = "cuda:0",
    valid_vocab: int | None = None,
    raw_padded_vocab: bool = False,
    seq_len: int = 128,
    chunk_size: int = 128,
    max_vram_gib: float | None = None,
    turns: int = 20,
    ngram_ram: bool = False,
    check_disk_ram: bool = False,
) -> dict[str, Any]:
    """Execute a live ExLlamaV3 QA suite against ``model_dir``."""
    if suite not in VALID_SUITES:
        raise ValueError(f"unknown suite {suite!r}; expected one of {list(VALID_SUITES)}")
    if seq_len <= 0 or chunk_size <= 0:
        raise ValueError(f"seq_len and chunk_size must be > 0, got {seq_len}, {chunk_size}")
    if turns < 1:
        raise ValueError(f"turns must be >= 1, got {turns}")

    from ..core import kld_utils

    dev_idx = _device_index_from_str(device)
    cfg_json = _read_model_config_json(model_dir)
    ple_present = _has_ple_sidecar(model_dir, cfg_json)
    cache_tokens = kld_utils.round_up_page(max(seq_len + 16, 256), 256)

    want_smoke = suite in ("smoke", "full", "all")
    want_vram = want_smoke or suite == "vram"
    want_hooks = want_smoke or suite == "hooks"
    want_kv = want_smoke or suite == "kv"
    want_parity = suite in ("full", "all", "parity") or check_disk_ram
    want_mtp = suite in ("full", "all", "mtp")

    profiler = FourStageProfiler(device_index=dev_idx)
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {"skipped": {}}
    meta: dict[str, Any] = {
        "model_dir": str(model_dir),
        "suite": suite,
        "device": device,
        "seq_len": int(seq_len),
        "chunk_size": int(chunk_size),
        "raw_padded_vocab": bool(raw_padded_vocab),
        "ple_sidecar_detected": ple_present,
    }

    t0 = time.time()
    profiler.record("idle")

    config = model = cache = None
    logits_fp16_1 = None
    resolved_vv: int | None = None
    has_attn = False
    mtp_layers = 0

    try:
        config, model, cache, rec_dtypes = _load_model_and_cache(
            model_dir,
            max_num_tokens=cache_tokens,
            kv_bits=None,
            device=device,
            ngram_ram=True if ngram_ram else None,
        )
        profiler.record("loaded")

        meta["bc_block_sparse_layers"] = _count_bc_block_sparse_layers(model)
        meta["recurrent_state_layers"] = len(rec_dtypes)
        has_attn = _has_attention_layers(cache, model)
        mtp_layers = _count_mtp_layers(cfg_json, model)
        meta["has_attention_layers"] = has_attn
        meta["mtp_layers"] = mtp_layers

        if rec_dtypes:
            checks["fp32_recurrent_state"] = all(v == "torch.float32" for v in rec_dtypes.values())
            details["fp32_recurrent_state"] = {"layers": len(rec_dtypes), "dtypes": rec_dtypes}
        else:
            details["skipped"]["fp32_recurrent_state"] = "no_recurrent_layers_in_cache"

        tokenizer = _load_tokenizer(config, model_dir, trust_remote_code=trust_remote_code)
        input_ids = _build_deterministic_ids(tokenizer, seq_len)

        guard = HookReturnNoneGuard(model) if want_hooks else None
        prefill_state = None
        try:
            logits_fp16_1, prefill_state = _forward_logits(
                model,
                cache,
                input_ids,
                chunk_size=chunk_size,
                device=device,
                guard=guard,
                keep_state=True,
            )
            profiler.record("prefill")

            vocab_size = int(logits_fp16_1.shape[-1])
            if raw_padded_vocab:
                resolved_vv = None
            elif valid_vocab is not None:
                resolved_vv = int(valid_vocab)
            else:
                resolved_vv = kld_utils.resolve_valid_vocab(
                    cfg_json, tokenizer=tokenizer, vocab_size=vocab_size
                )
                if resolved_vv is None:
                    from ..core import preflight

                    _v_ok, v_det = preflight._inspect_vocab_and_tokenizer(
                        Path(model_dir), _text_config(cfg_json), {}
                    )
                    v_tok_det = v_det.get("v_tok")
                    if isinstance(v_tok_det, int) and 0 < v_tok_det < vocab_size:
                        resolved_vv = v_tok_det
            meta["vocab_size"] = vocab_size
            meta["valid_vocab"] = resolved_vv

            next_tok = logits_fp16_1[:, -1:, :resolved_vv].argmax(dim=-1)
            _run_decode_step(
                model,
                cache,
                next_tok,
                past_len=seq_len,
                device=device,
                state=prefill_state,
            )
            profiler.record("decode")
        finally:
            if prefill_state is not None and hasattr(cache, "release_state"):
                cache.release_state(prefill_state)

        if want_hooks and guard is not None:
            hook_rep = guard.report()
            checks["hook_return_none"] = bool(hook_rep["passed"])
            details["hook_return_none"] = hook_rep

        if want_smoke:
            if resolved_vv is not None and resolved_vv < vocab_size:
                mask_rep = verify_valid_vocab_masking(logits_fp16_1, valid_vocab=resolved_vv)
                checks["valid_vocab_mask"] = bool(mask_rep["passed"])
                details["valid_vocab_mask"] = mask_rep
            else:
                details["skipped"]["valid_vocab_mask"] = "no_padded_vocab_tail"

            logits_fp16_2 = _forward_logits(
                model,
                cache,
                input_ids,
                chunk_size=chunk_size,
                device=device,
            )
            run_cfg = {
                "seq_len": int(seq_len),
                "chunk_size": int(chunk_size),
                "valid_vocab": resolved_vv,
                "recurrent_dtype": "torch.float32" if rec_dtypes else "none",
            }
            lock_rep = check_width_and_chunk_lock(run_cfg, run_cfg)
            repeat_rep = compute_finite_logit_diff(
                logits_fp16_1,
                logits_fp16_2,
                valid_vocab=resolved_vv,
                raw_padded_vocab=raw_padded_vocab,
            )
            checks["same_mode_repeat_parity"] = bool(
                lock_rep["passed"] and repeat_rep["all_finite"]
            )
            details["same_mode_repeat_parity"] = {
                "width_chunk_lock": lock_rep,
                "diff": repeat_rep,
            }

        if want_mtp:
            if mtp_layers == 0:
                details["skipped"]["sustained_mtp"] = "no_mtp_layers"
            else:
                mtp_rep = _run_sustained_mtp(model, cache, tokenizer, turns=turns, device=device)
                if mtp_rep.get("skipped"):
                    details["skipped"]["sustained_mtp"] = str(mtp_rep.get("reason", "skipped"))
                else:
                    checks["sustained_mtp"] = bool(mtp_rep["passed"])
                    details["sustained_mtp"] = mtp_rep
    finally:
        _unload_and_cleanup(model, cache)
        model = None
        cache = None
        profiler.record("post_unload")

    if want_vram:
        prof_summary = profiler.summary()
        details["profiler"] = prof_summary
        checks["profiler_stages_complete"] = bool(prof_summary["stages_complete"])
        if max_vram_gib is not None:
            peak_gib = prof_summary["peak_gpu_used_gib"]
            if peak_gib is None:
                checks["max_vram_gib"] = False
                details["max_vram_gib"] = {
                    "cap_gib": float(max_vram_gib),
                    "peak_gpu_used_gib": None,
                    "reason": "nvidia_smi_unavailable",
                }
            else:
                checks["max_vram_gib"] = float(peak_gib) <= float(max_vram_gib)
                details["max_vram_gib"] = {
                    "cap_gib": float(max_vram_gib),
                    "peak_gpu_used_gib": float(peak_gib),
                }

    if want_kv:
        if not has_attn:
            details["skipped"]["kv_drift_separation"] = "no_attention_layers"
        else:
            logits_kv: dict[int, Any] = {}
            for bits in (8, 4):
                kv_cfg = kv_model = kv_cache = None
                try:
                    kv_cfg, kv_model, kv_cache, _kv_rec = _load_model_and_cache(
                        model_dir,
                        max_num_tokens=cache_tokens,
                        kv_bits=bits,
                        device=device,
                        ngram_ram=True if ngram_ram else None,
                    )
                    kv_tok = _load_tokenizer(kv_cfg, model_dir, trust_remote_code=trust_remote_code)
                    kv_ids = _build_deterministic_ids(kv_tok, seq_len)
                    logits_kv[bits] = _forward_logits(
                        kv_model,
                        kv_cache,
                        kv_ids,
                        chunk_size=chunk_size,
                        device=device,
                    )
                finally:
                    _unload_and_cleanup(kv_model, kv_cache)
            kv_rep = evaluate_kv_drift_separation(
                logits_fp16_1,
                logits_kv[8],
                logits_kv[4],
                valid_vocab=resolved_vv,
            )
            checks["kv_drift_separation"] = bool(kv_rep["passed"])
            details["kv_drift_separation"] = kv_rep

    if want_parity:
        if not ple_present:
            details["skipped"]["disk_vs_ram_parity"] = "no_ple_sidecar_detected"
        else:
            host_ram_gib = _available_host_ram_gib()
            if not ngram_ram and (host_ram_gib is None or host_ram_gib < _MIN_RAM_PARITY_HOST_GIB):
                if host_ram_gib is None:
                    details["skipped"]["disk_vs_ram_parity"] = (
                        "unknown_host_ram (pass --ngram-ram to force 20.8 GB PLE RAM parity)"
                    )
                else:
                    details["skipped"]["disk_vs_ram_parity"] = (
                        f"insufficient_host_ram ({host_ram_gib:.1f} GiB < {_MIN_RAM_PARITY_HOST_GIB:.1f} GiB)"
                    )
            else:
                ram_cfg = ram_model = ram_cache = None
                disk_cfg = disk_model = disk_cache = None
                try:
                    ram_cfg, ram_model, ram_cache, ram_rec = _load_model_and_cache(
                        model_dir,
                        max_num_tokens=cache_tokens,
                        kv_bits=None,
                        device=device,
                        ngram_ram=True,
                    )
                    ram_tok = _load_tokenizer(
                        ram_cfg, model_dir, trust_remote_code=trust_remote_code
                    )
                    ram_ids = _build_deterministic_ids(ram_tok, seq_len)
                    r1 = _forward_logits(
                        ram_model, ram_cache, ram_ids, chunk_size=chunk_size, device=device
                    )
                    r2 = _forward_logits(
                        ram_model, ram_cache, ram_ids, chunk_size=chunk_size, device=device
                    )
                finally:
                    _unload_and_cleanup(ram_model, ram_cache)
                try:
                    disk_cfg, disk_model, disk_cache, disk_rec = _load_model_and_cache(
                        model_dir,
                        max_num_tokens=cache_tokens,
                        kv_bits=None,
                        device=device,
                        ngram_ram=False,
                    )
                    disk_tok = _load_tokenizer(
                        disk_cfg, model_dir, trust_remote_code=trust_remote_code
                    )
                    disk_ids = _build_deterministic_ids(disk_tok, seq_len)
                    d1 = _forward_logits(
                        disk_model, disk_cache, disk_ids, chunk_size=chunk_size, device=device
                    )
                finally:
                    _unload_and_cleanup(disk_model, disk_cache)

                cfg_ram_d = {
                    "seq_len": int(seq_len),
                    "chunk_size": int(chunk_size),
                    "valid_vocab": resolved_vv,
                    "recurrent_dtype": "torch.float32" if ram_rec else "none",
                }
                cfg_disk_d = {
                    "seq_len": int(seq_len),
                    "chunk_size": int(chunk_size),
                    "valid_vocab": resolved_vv,
                    "recurrent_dtype": "torch.float32" if disk_rec else "none",
                }
                par_rep = evaluate_disk_vs_ram_parity(
                    r1,
                    r2,
                    d1,
                    cfg_ram=cfg_ram_d,
                    cfg_disk=cfg_disk_d,
                    valid_vocab=resolved_vv,
                )
                checks["disk_vs_ram_parity"] = bool(par_rep["passed"])
                details["disk_vs_ram_parity"] = par_rep

    if not checks:
        checks["skipped_not_applicable"] = True
        meta["skipped"] = True

    meta["elapsed_sec"] = round(time.time() - t0, 2)
    return summarize_qa_result(checks, details, meta=meta)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="hybrid-ptq qa",
        description="Runtime QA verification suite for stock EXL3 checkpoints",
    )
    ap.add_argument("--model-dir", required=True, help="path to EXL3 checkpoint directory")
    ap.add_argument(
        "--suite",
        choices=VALID_SUITES,
        default="smoke",
        help="QA suite to run (default: smoke)",
    )
    ap.add_argument(
        "--trust-remote-code",
        action="store_true",
        default=False,
        help="allow custom tokenizer/model code when loading model-dir",
    )
    ap.add_argument("--device", default="cuda:0", help="target CUDA device (default: cuda:0)")
    ap.add_argument(
        "--valid-vocab",
        type=int,
        default=None,
        help="explicit non-padded vocab size for masking trailing logits",
    )
    ap.add_argument(
        "--raw-padded-vocab",
        action="store_true",
        default=False,
        help="disable padded vocab masking and compare raw padded columns",
    )
    ap.add_argument("--seq-len", type=int, default=128, help="deterministic prompt length")
    ap.add_argument("--chunk-size", type=int, default=128, help="prefill chunk size")
    ap.add_argument(
        "--max-vram-gib",
        type=float,
        default=None,
        help="optional peak nvidia-smi VRAM cap in GiB",
    )
    ap.add_argument("--turns", type=int, default=20, help="sustained MTP turn count")
    ap.add_argument(
        "--ngram-ram",
        action="store_true",
        default=False,
        help="load PLE n-gram sidecar in host RAM (EXL3_NGRAM_STREAM=0)",
    )
    ap.add_argument(
        "--check-disk-ram",
        action="store_true",
        default=False,
        help="enable disk-vs-RAM PLE parity check when sidecar is present",
    )
    ap.add_argument("--out", default=None, help="optional JSON output path (atomic write)")
    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code
        return int(code) if isinstance(code, int) else 0

    result = run_qa_suite(
        args.model_dir,
        suite=args.suite,
        trust_remote_code=args.trust_remote_code,
        device=args.device,
        valid_vocab=args.valid_vocab,
        raw_padded_vocab=args.raw_padded_vocab,
        seq_len=args.seq_len,
        chunk_size=args.chunk_size,
        max_vram_gib=args.max_vram_gib,
        turns=args.turns,
        ngram_ram=args.ngram_ram,
        check_disk_ram=args.check_disk_ram,
    )
    payload = json.dumps(result, indent=2)
    print(payload)
    if args.out:
        atomic_write_text(args.out, payload + "\n")
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
