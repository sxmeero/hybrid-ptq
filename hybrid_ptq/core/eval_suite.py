"""Unified evaluation suite for stock EXL3 hybrid checkpoints.

Tasks:
  ppl        16-chunk WT2/Code PPL (512 scored tokens per 1024-token chunk)
  micro      20-item micro eval (greedy, max 24 tokens, enable_thinking=False)
  cap50      50-item capability eval (GSM8K max 512, Python max 128, greedy)
  kld256     public_256_fix 513-cell KLD (58 docs, 11,340 positions)
  kld574     matched 574-doc <=8K KLD (645,289 positions)
  kldheld    held-out golden 513-cell KLD (--golden-heldout)
  speed      L4 decode tok/s at ~4K context, 512 tokens, FP32 GDN state + q8 / q4 attention KV
  parity     1-chunk EXL3-vs-HF NLL parity check

Runtime invariants everywhere: Cache(recurrent_dtype=torch.float) -> FP32 GDN state ALWAYS;
attention KV cache may be quantized (q8/q4) for speed runs.  KLD/PPL/generation use fp16 KV to
match Phase 3 matched baselines.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import time
from pathlib import Path

from . import fp32_state, kld_utils
from .atomic_io import atomic_write_text

VALID_TASKS = ("ppl", "micro", "cap50", "kld256", "kld574", "kldheld", "speed", "parity")

MICRO_PROMPTS = [
    ("What is 37 * 24? Answer with just the number.", "888"),
    ("What is 144 / 12 + 19? Answer with just the number.", "31"),
    (
        "What does Python print for `print(len([x for x in range(10) if x % 2 == 0]))`? Answer with just the number.",
        "5",
    ),
    ("What does Python print for `print(sum(range(1, 11)))`? Answer with just the number.", "55"),
    ("What does Python print for `print('abcdef'[::-1][:3])`? Answer with just the string.", "fed"),
    ("What does Python print for `print(2 ** 10)`? Answer with just the number.", "1024"),
    (
        "If a store sells 3 pens for $12, how much do 7 pens cost? Answer with just the number.",
        "28",
    ),
    (
        "What is the 7th Fibonacci number where F(1)=1, F(2)=1, F(3)=2? Answer with just the number.",
        "13",
    ),
    (
        "In Python, what is the output of `print({1, 2, 3} & {2, 3, 4})`? Answer with just the set.",
        "{2, 3}",
    ),
    (
        "What is the time complexity of binary search on n sorted elements? Answer in Big-O notation only.",
        "O(log n)",
    ),
    ("What is 19 * 23 - 17? Answer with just the number.", "420"),
    (
        "A jacket costs $80 and is discounted by 15%. What is the sale price in dollars? Answer with just the number.",
        "68",
    ),
    ("Solve for x: 3x + 14 = 50. Answer with just the number.", "12"),
    ("What is 7 ** 3? Answer with just the number.", "343"),
    (
        "What does Python print for `print(sum(x * x for x in range(1, 7)))`? Answer with just the number.",
        "91",
    ),
    (
        "What does Python print for `print('-'.join(sorted(['cat', 'ant', 'bee'])))`? Answer with just the string.",
        "ant-bee-cat",
    ),
    (
        "What does Python print for `print((29 % 6) * (29 // 6))`? Answer with just the number.",
        "20",
    ),
    (
        "What does Python print for `import math; print(math.factorial(6))`? Answer with just the number.",
        "720",
    ),
    (
        "What does Python print for `print(sum(a * b for a, b in zip([2, 3, 4], [5, 6, 7])))`? Answer with just the number.",
        "56",
    ),
    (
        "What is the worst-case time complexity of merge sort on n elements? Answer in Big-O notation only.",
        "O(n log n)",
    ),
]


def log(msg: str, prefix: str = "eval") -> None:
    print(f"[{prefix} {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------------------------


def score_micro(expected: str, answer: str):
    exp_l = expected.lower().strip()
    ans_l = answer.lower().strip()
    ok = exp_l in ans_l
    if re.fullmatch(r"[a-z0-9_-]+", exp_l):
        strict = bool(re.search(rf"(?<![a-z0-9_]){re.escape(exp_l)}(?![a-z0-9_])", ans_l))
    else:
        strict = exp_l in ans_l
    return ok, strict


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s.strip()).lower()


def extract_python_candidate(answer: str) -> str:
    ans = answer.strip()
    m = re.search(r"```(?:[A-Za-z0-9_+-]*)?\s*\n?(.*?)```", ans, re.S)
    if m:
        ans = m.group(1).strip()
    else:
        lines = [ln for ln in ans.splitlines() if ln.strip()]
        if len(lines) > 1:
            ans = lines[-1].strip()
    ans = ans.strip().strip("`").strip()
    if ans.endswith("."):
        ans = ans[:-1].rstrip().strip("`").strip()
    return ans


def extract_final_number(answer: str):
    ms = re.findall(r"####\s*\$?\s*([-+]?\d[\d,]*(?:\.\d+)?)", answer)
    if ms:
        return ms[-1].replace(",", "")
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", answer)
    return nums[-1].replace(",", "") if nums else None


def score_cap_item(item: dict, answer: str):
    if item["kind"] == "gsm8k":
        got = extract_final_number(answer)
        try:
            ok = got is not None and abs(float(got) - float(item["expected"])) <= 1e-4 * max(
                1.0, abs(float(item["expected"]))
            )
        except (TypeError, ValueError):
            ok = False
        return ok, False
    cand = extract_python_candidate(answer)
    e, c = _norm(item["expected"]), _norm(cand)
    strict = bool(c) and c == e
    substr = bool(e) and e in c
    return strict, substr


# ---------------------------------------------------------------------------------------------
# Model load + forward
# ---------------------------------------------------------------------------------------------


def load_exl3(
    model_dir: str,
    device: str = "cuda:0",
    max_num_tokens: int = 8192,
    kv_bits: int | None = None,
    use_cache: bool = True,
    ngram_ram: bool | None = None,
):
    if kv_bits is not None and int(kv_bits) not in (4, 8):
        raise ValueError(f"kv_bits must be 4 or 8 (or None for fp16), got {kv_bits!r}")
    import torch
    from exllamav3 import Cache, Config, Model, Tokenizer
    from exllamav3.cache import CacheLayer_quant

    old_ngram_stream = os.environ.get("EXL3_NGRAM_STREAM")
    if ngram_ram is not None:
        # Qwen4 PLE n-gram sidecar: RAM (~20.8 GB host RAM) vs disk-streamed.
        os.environ["EXL3_NGRAM_STREAM"] = "0" if ngram_ram else "1"
    try:
        config = Config.from_directory(str(model_dir))
        tokenizer = Tokenizer.from_config(config)
        model = Model.from_config(config)
        cache = None
        if use_cache:
            if kv_bits:
                cache = Cache(
                    model,
                    max_num_tokens=max_num_tokens,
                    max_batch_size=1,
                    layer_type=CacheLayer_quant,
                    k_bits=int(kv_bits),
                    v_bits=int(kv_bits),
                    recurrent_dtype=torch.float,
                )
            else:
                cache = Cache(
                    model,
                    max_num_tokens=max_num_tokens,
                    max_batch_size=1,
                    recurrent_dtype=torch.float,
                )
        model.load(device)
    finally:
        if ngram_ram is not None:
            if old_ngram_stream is None:
                os.environ.pop("EXL3_NGRAM_STREAM", None)
            else:
                os.environ["EXL3_NGRAM_STREAM"] = old_ngram_stream
    if cache is not None:
        # hard invariant: GDN/Mamba recurrent_state pooled tensors are FP32 in the cache
        rec_dtypes = fp32_state.assert_exllamav3_cache_fp32(cache, context=model_dir)
        info = {
            "recurrent_dtype": "torch.float32",
            "recurrent_state_layers": len(rec_dtypes),
            "kv_bits": kv_bits or "fp16",
            "ngram_ram": None if ngram_ram is None else bool(ngram_ram),
        }
        log(f"loaded {model_dir}: cache={info}", "eval-load")
    return config, model, tokenizer, cache


def _safe_ppl_exp(nll: float, count: int, label: str) -> float:
    if count <= 0:
        raise ValueError(f"{label}: scored 0 tokens")
    if not math.isfinite(nll):
        raise ValueError(f"{label}: non-finite NLL {nll!r}")
    avg = nll / count
    if not math.isfinite(avg) or avg > 700.0:
        raise ValueError(f"{label}: NLL/token {avg!r} overflows exp()")
    return round(math.exp(avg), 4)


def chunk_nll_from_logits(
    logits, target, slice_size: int = 128, valid_vocab: int | None = None
) -> tuple[float, int]:
    import torch
    import torch.nn.functional as F

    nll = 0.0
    n = logits.shape[0]
    with torch.no_grad():
        for s in range(0, n, slice_size):
            e = min(s + slice_size, n)
            sl = kld_utils.mask_padded_vocab(logits[s:e].float(), valid_vocab)
            lp = F.log_softmax(sl, dim=-1)
            tgt = target[s:e]
            nll += float(-lp.gather(1, tgt.unsqueeze(1)).sum().item())
    return nll, n


def _effective_ngram_mode(ngram_ram: bool | None = None) -> str:
    if ngram_ram is not None:
        return "ram" if bool(ngram_ram) else "disk"
    return "disk" if os.environ.get("EXL3_NGRAM_STREAM") == "1" else "ram"


def eval_ppl(
    model,
    tokenizer_hf,
    eval_dir: Path,
    n_chunks: int = 16,
    chunk_len: int = 1024,
    first: int = 512,
    device: str = "cuda:0",
    valid_vocab: int | None = None,
    ngram_ram: bool | None = None,
):
    import torch

    out: dict = {
        "_meta": {"ngram_mode": _effective_ngram_mode(ngram_ram), "valid_vocab": valid_vocab}
    }
    with torch.no_grad():
        for name, fname in (("wt2", "wt2_eval.txt"), ("code", "code_eval.txt")):
            text = (eval_dir / fname).read_text(encoding="utf-8")
            ids = tokenizer_hf(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
            nll8 = nll16 = nll_old8 = nll_old16 = 0.0
            c8 = c16 = co8 = co16 = 0
            t0 = time.time()
            for ci in range(n_chunks):
                s = ci * chunk_len
                if s + chunk_len > ids.numel():
                    break
                chunk = ids[s : s + chunk_len].unsqueeze(0).to(device)
                logits = model.forward(chunk, {"attn_mode": "flash_attn_nc"})
                if logits.dim() == 3:
                    logits = logits[0]
                v, c = chunk_nll_from_logits(
                    logits[first - 1 : chunk_len - 1],
                    chunk[0, first:chunk_len],
                    valid_vocab=valid_vocab,
                )
                vo, co = chunk_nll_from_logits(
                    logits[first : chunk_len - 1],
                    chunk[0, first + 1 : chunk_len],
                    valid_vocab=valid_vocab,
                )
                nll16 += v
                c16 += c
                nll_old16 += vo
                co16 += co
                if ci < 8:
                    nll8 += v
                    c8 += c
                    nll_old8 += vo
                    co8 += co
                del logits
            if c16 == 0:
                raise ValueError(
                    f"eval_ppl scored 0 tokens for {name} "
                    f"(ids={ids.numel()}, chunk_len={chunk_len}, first={first}, n_chunks={n_chunks})"
                )
            out[name] = {
                "ppl8": _safe_ppl_exp(nll8, c8, f"{name}/ppl8") if c8 > 0 else None,
                "ppl16": _safe_ppl_exp(nll16, c16, f"{name}/ppl16"),
                "nll16": round(nll16, 4),
                "tokens16": c16,
                "ppl16_old511": (
                    _safe_ppl_exp(nll_old16, co16, f"{name}/ppl16_old511") if co16 > 0 else None
                ),
                "sec": round(time.time() - t0, 1),
            }
    return out


def eval_ppl_hf(
    hf_dir: str,
    eval_dir: Path,
    n_chunks: int = 1,
    chunk_len: int = 1024,
    first: int = 512,
    trust_remote_code: bool = False,
    device: str | None = None,
    device_map: str = "auto",
    valid_vocab: int | None = None,
):
    import torch
    from transformers import AutoModelForCausalLM

    tok = load_hf_tokenizer(hf_dir, trust_remote_code=trust_remote_code)
    effective_map = device if (device and device_map == "device") else device_map
    model = AutoModelForCausalLM.from_pretrained(  # nosec B615
        hf_dir,
        dtype=torch.bfloat16,
        device_map=effective_map,
        trust_remote_code=bool(trust_remote_code),
    ).eval()
    try:
        input_dev = next(model.parameters()).device
    except (StopIteration, AttributeError):
        input_dev = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    out = {}
    with torch.no_grad():
        for name, fname in (("wt2", "wt2_eval.txt"), ("code", "code_eval.txt")):
            text = (eval_dir / fname).read_text(encoding="utf-8")
            ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
            nll = 0.0
            cnt = 0
            for ci in range(n_chunks):
                s = ci * chunk_len
                if s + chunk_len > ids.numel():
                    break
                chunk = ids[s : s + chunk_len].unsqueeze(0).to(input_dev)
                logits = model(input_ids=chunk, use_cache=False).logits[0]
                v, c = chunk_nll_from_logits(
                    logits[first - 1 : chunk_len - 1],
                    chunk[0, first:chunk_len].to(logits.device),
                    valid_vocab=valid_vocab,
                )
                nll += v
                cnt += c
                del logits
            if cnt == 0:
                raise ValueError(
                    f"eval_ppl_hf scored 0 tokens for {name} "
                    f"(ids={ids.numel()}, chunk_len={chunk_len}, first={first}, n_chunks={n_chunks})"
                )
            out[name] = {
                "ppl": _safe_ppl_exp(nll, cnt, f"{name}/hf"),
                "nll": round(nll, 4),
                "tokens": cnt,
            }
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------------------------
# Generation evals
# ---------------------------------------------------------------------------------------------


def make_generator(model, tokenizer, cache):
    from exllamav3 import Generator
    from exllamav3.generator.sampler import ArgmaxSampler

    return Generator(
        model=model,
        cache=cache,
        tokenizer=tokenizer,
        max_batch_size=4,
        max_chunk_size=2048,
        sampler=ArgmaxSampler(),
    )


def load_hf_tokenizer(path, trust_remote_code: bool = False):
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(  # nosec B615
            path, trust_remote_code=bool(trust_remote_code)
        )
    except Exception as exc:
        if not trust_remote_code:
            raise ValueError(
                f"failed to load tokenizer from {path} with trust_remote_code=False ({exc}); "
                "if this model uses custom tokenizer code (e.g. Qwen4), audit the repo and "
                "re-run with --trust-remote-code"
            ) from exc
        raise


def render_chat(tokenizer, prompt: str, trust_remote_code: bool = False) -> str:
    if getattr(tokenizer, "hf_tokenizer", None) is None:
        tokenizer.hf_tokenizer = load_hf_tokenizer(
            tokenizer.config.directory, trust_remote_code=trust_remote_code
        )
    msgs = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.hf_tokenizer.apply_chat_template(
            msgs,
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.hf_tokenizer.apply_chat_template(
            msgs,
            add_generation_prompt=True,
            tokenize=False,
        )


def stop_token_ids(tokenizer) -> list[int]:
    ids = []
    if tokenizer.eos_token_id is not None:
        ids.append(int(tokenizer.eos_token_id))
    try:
        enc = tokenizer.encode("<|im_end|>", encode_special_tokens=True)
        if enc.numel() == 1:
            ids.append(int(enc[0, 0].item()))
    except (AttributeError, RuntimeError, TypeError, ValueError):
        ids = list(ids)
    return list(dict.fromkeys(ids))


def generate_one(
    gen, tokenizer, prompt: str, max_new_tokens: int, trust_remote_code: bool = False
) -> tuple[str, float, int]:
    from exllamav3.generator.sampler import ArgmaxSampler

    t0 = time.time()
    rendered = (
        render_chat(tokenizer, prompt, trust_remote_code=True)
        if trust_remote_code
        else render_chat(tokenizer, prompt)
    )
    text, res = gen.generate(
        prompt=rendered,
        max_new_tokens=max_new_tokens,
        sampler=ArgmaxSampler(),
        completion_only=True,
        encode_special_tokens=True,
        return_last_results=True,
        stop_conditions=stop_token_ids(tokenizer),
    )
    ans = text or ""
    out_tokens = (res or {}).get("new_tokens")
    if out_tokens is None:
        try:
            enc = tokenizer.encode(ans, encode_special_tokens=True)
            out_tokens = int(enc.numel()) if hasattr(enc, "numel") else len(enc)
        except (AttributeError, RuntimeError, TypeError, ValueError):
            out_tokens = len(ans.split())
    return ans, time.time() - t0, int(out_tokens or 0)


def eval_micro(gen, tokenizer, trust_remote_code: bool = False):
    passed = strict = orig10 = 0
    details = []
    t0 = time.time()
    for idx, (prompt, expected) in enumerate(MICRO_PROMPTS):
        ans, _, _ = generate_one(gen, tokenizer, prompt, 24, trust_remote_code=trust_remote_code)
        ok, sok = score_micro(expected, ans)
        passed += int(ok)
        strict += int(sok)
        if ok and idx < 10:
            orig10 += 1
        details.append({"expected": expected, "got": ans[:80], "ok": ok, "strict_ok": sok})
    return {
        "micro_eval": f"{passed}/20",
        "micro_strict": f"{strict}/20",
        "micro_orig10": f"{orig10}/10",
        "micro_pass": passed,
        "micro_strict_pass": strict,
        "micro_orig10_pass": orig10,
        "micro_sec": round(time.time() - t0, 1),
        "micro_details": details,
    }


def eval_cap50(gen, tokenizer, cap_json: Path, trust_remote_code: bool = False):
    data = json.loads(Path(cap_json).read_text(encoding="utf-8"))
    items = data["items"]
    details = []
    t0 = time.time()
    for item in items:
        max_tok = int(item.get("max_new_tokens", 512 if item["kind"] == "gsm8k" else 128))
        ans, sec, out_tokens = generate_one(
            gen, tokenizer, item["prompt"], max_tok, trust_remote_code=trust_remote_code
        )
        ok, extra = score_cap_item(item, ans)
        # `got` is a bounded log preview only; out_chars/out_tokens record the full output.
        details.append(
            {
                "id": item["id"],
                "kind": item["kind"],
                "ok": ok,
                "extra": extra,
                "got": ans[:200],
                "out_chars": len(ans),
                "out_tokens": out_tokens,
                "sec": round(sec, 2),
            }
        )
    gsm = [d for d in details if d["kind"] == "gsm8k"]
    py = [d for d in details if d["kind"] != "gsm8k"]
    return {
        "cap50": {
            "gsm8k": sum(d["ok"] for d in gsm),
            "gsm8k_n": len(gsm),
            "python": sum(d["ok"] for d in py),
            "python_n": len(py),
            "total": sum(d["ok"] for d in details),
            "n": len(details),
        },
        "cap50_sec": round(time.time() - t0, 1),
        "cap50_details": details,
    }


def eval_speed(
    gen,
    tokenizer,
    prompt_tokens: int = 4000,
    gen_tokens: int = 512,
    kv_bits: int | None = None,
    trust_remote_code: bool = False,
):
    """Measure L4 prefill and decode throughput with FP32 GDN state.

    No stop conditions are applied (so EOS cannot truncate the timed decode), a short warmup
    runs first, prefill is timed with a 1-token generation, and decode speed uses the actual
    generated token count over (total - prefill).  This avoids the old bug where an early EOS
    still divided requested gen_tokens by wall time and reported impossible L4 speeds.
    """
    from exllamav3.generator.sampler import ArgmaxSampler

    filler = "The quick brown fox jumps over the lazy dog. " * ((prompt_tokens // 10) + 1)

    # Distinct prompts prevent prefix-cache hits between warmup, prefill timing and decode timing.
    def _rc(p: str) -> str:
        return (
            render_chat(tokenizer, p, trust_remote_code=True)
            if trust_remote_code
            else render_chat(tokenizer, p)
        )

    warmup_prompt = _rc("Warmup. " * 16)
    prefill_prompt = _rc("A: " + filler[: prompt_tokens * 4])
    full_prompt = _rc("B: " + filler[: prompt_tokens * 4])
    ids = tokenizer.encode(full_prompt, encode_special_tokens=True)
    sampler = ArgmaxSampler()

    # warmup: touch kernels, clocks and cache pages before timing (different prompt)
    gen.generate(
        prompt=warmup_prompt,
        max_new_tokens=8,
        sampler=sampler,
        completion_only=True,
        encode_special_tokens=True,
        stop_conditions=[],
        return_last_results=True,
    )
    # cold prefill (+ 1 decode token) timing on its own prompt
    t0 = time.time()
    _, pre_res = gen.generate(
        prompt=prefill_prompt,
        max_new_tokens=1,
        sampler=sampler,
        completion_only=True,
        encode_special_tokens=True,
        stop_conditions=[],
        return_last_results=True,
    )
    prefill_sec = time.time() - t0
    # full timed generation with no stop conditions on a third prompt
    t0 = time.time()
    _, last = gen.generate(
        prompt=full_prompt,
        max_new_tokens=int(gen_tokens),
        sampler=sampler,
        completion_only=True,
        encode_special_tokens=True,
        stop_conditions=[],
        return_last_results=True,
    )
    total_sec = time.time() - t0
    actual = int((last or {}).get("new_tokens", gen_tokens))
    prompt_n = int((last or {}).get("prompt_tokens", int(ids.shape[-1])))
    if actual <= 0:
        raise RuntimeError(f"speed eval generated no tokens (last={last!r})")
    decode_sec = total_sec - prefill_sec
    if decode_sec <= 0.0:
        raise ValueError(
            f"invalid speed timing: total_sec ({total_sec:.6f}) <= prefill_sec ({prefill_sec:.6f})"
        )
    decode_tokens = max(actual - 1, 1)
    return {
        "speed_prompt_tokens": prompt_n,
        "speed_gen_tokens": actual,
        "speed_requested_gen_tokens": int(gen_tokens),
        "speed_decode_tokens": decode_tokens,
        "speed_prefill_sec": round(prefill_sec, 3),
        "speed_decode_sec": round(decode_sec, 3),
        "speed_total_sec": round(total_sec, 3),
        "speed_prefill_tok_s": round(prompt_n / max(prefill_sec, 1e-6), 2),
        "speed_tok_s": round(decode_tokens / decode_sec, 2),
        "speed_total_tok_s": round(actual / max(total_sec, 1e-6), 2),
        "speed_sec": round(decode_sec, 2),
        "kv_bits": int(kv_bits) if kv_bits else "fp16",
        "recurrent_dtype": "fp32",
    }


def run_speed_kv(
    model_dir: str,
    eval_dir: Path,
    kv_bits_list: tuple[int, ...] = (8, 4),
    device: str = "cuda:0",
    prompt_tokens: int = 4000,
    gen_tokens: int = 512,
    ngram_modes: list[str] | None = None,
    trust_remote_code: bool = False,
) -> dict:
    """L4 decode tok/s with FP32 GDN state + quantized attention KV (q8 / q4).

    ``ngram_modes``: optional list of "ram"/"disk" for PLE n-gram sidecar placement. The RAM
    armed run writes the primary speed_kv* keys (and sets ngram_mode="ram"); the disk run
    writes speed_kv*_ngram_disk. None preserves the legacy default (no explicit override).
    """
    import torch

    out = {}
    modes = list(ngram_modes) if ngram_modes else [None]
    for mi, mode in enumerate(modes):
        ngram_ram = {"ram": True, "disk": False, None: None}[mode]
        suffix = "" if (mode is None or mode == "ram" or mi == 0) else f"_ngram_{mode}"
        if mode == "disk" and modes and "ram" in modes:
            suffix = "_ngram_disk"
        for kv in kv_bits_list:
            config, model, tokenizer, cache = load_exl3(
                model_dir,
                device,
                max_num_tokens=8192,
                kv_bits=int(kv),
                use_cache=True,
                ngram_ram=ngram_ram,
            )
            tokenizer.hf_tokenizer = load_hf_tokenizer(
                model_dir, trust_remote_code=trust_remote_code
            )
            gen = make_generator(model, tokenizer, cache)
            res = eval_speed(
                gen,
                tokenizer,
                prompt_tokens=prompt_tokens,
                gen_tokens=gen_tokens,
                kv_bits=int(kv),
                trust_remote_code=trust_remote_code,
            )
            res["ngram_mode"] = mode or "default"
            out[f"speed_kv{kv}{suffix}"] = res
            log(
                f"speed KV{kv} ngram={res['ngram_mode']}: {res['speed_tok_s']} tok/s "
                f"({res['speed_sec']}s, prompt={res['speed_prompt_tokens']} "
                f"gen={res['speed_gen_tokens']})",
                "eval-speed",
            )
            del gen, cache, model, config, tokenizer
            gc.collect()
            torch.cuda.empty_cache()
        config, model, tokenizer, cache = load_exl3(
            model_dir,
            device,
            max_num_tokens=8192,
            kv_bits=None,
            use_cache=True,
            ngram_ram=ngram_ram,
        )
        tokenizer.hf_tokenizer = load_hf_tokenizer(model_dir, trust_remote_code=trust_remote_code)
        gen = make_generator(model, tokenizer, cache)
        res = eval_speed(
            gen,
            tokenizer,
            prompt_tokens=prompt_tokens,
            gen_tokens=gen_tokens,
            kv_bits=None,
            trust_remote_code=trust_remote_code,
        )
        res["ngram_mode"] = mode or "default"
        out[f"speed_kvfp16{suffix}"] = res
        log(f"speed KVfp16 ngram={res['ngram_mode']}: {res['speed_tok_s']} tok/s", "eval-speed")
        del gen, cache, model, config, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------------------------
# Challenge public KLD
# ---------------------------------------------------------------------------------------------


def _golden_valid_vocab(
    golden_dir: str | Path, explicit_valid_vocab: int | None, raw_padded: bool
) -> int | None:
    """Align student KLD masking with a golden directory's own valid_vocab unless overridden."""
    if raw_padded:
        return None
    if explicit_valid_vocab is not None:
        return int(explicit_valid_vocab)
    meta_path = Path(golden_dir) / "kld.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(f"corrupt or unreadable golden metadata {meta_path}: {exc}") from exc
        if not isinstance(meta, dict):
            raise ValueError(f"invalid golden metadata {meta_path}: expected JSON object")
        vv = meta.get("valid_vocab")
        if vv is None:
            return None
        if isinstance(vv, bool):
            raise ValueError(f"invalid valid_vocab in {meta_path}: {vv!r}")
        return int(vv)
    return None


def eval_public_kld(
    model_dir: str,
    golden_dir: str,
    score_py: str,
    out_path: str | None = None,
    label: str | None = None,
    max_tokens: int = 0,
    max_docs: int = 0,
    kv_bits: int = 0,
    device: str = "cuda:0",
    chunk_rows: int = 128,
    prefill_chunk: int = 4096,
    valid_vocab: int | None = None,
    ngram_ram: bool | None = None,
) -> dict:
    """Score golden docs (filtered by doc tokens <= max_tokens) with 513-cell KLD."""
    import torch

    score_mod = kld_utils.load_score_module(score_py)
    ref = score_mod.Reference(golden_dir)
    all_ids = list(range(ref.n_docs))
    excluded = 0
    if max_tokens > 0:
        kept = [d for d in all_ids if int(ref.docs[d]["tokens"]) <= max_tokens]
        excluded = len(all_ids) - len(kept)
        all_ids = kept
    if max_docs > 0:
        all_ids = all_ids[:max_docs]
    if not all_ids:
        raise ValueError(
            f"eval_public_kld: 0 docs remain after filtering "
            f"(ref.n_docs={ref.n_docs}, max_tokens={max_tokens}, max_docs={max_docs})"
        )
    max_tok = max(int(ref.docs[d]["tokens"]) for d in all_ids)
    cache_max = kld_utils.round_up_page(max_tok, 256)
    t0 = time.time()
    config, model, cache = kld_utils.load_model_with_cache(
        model_dir,
        cache_max,
        kv_bits=kv_bits,
        device=device,
        ngram_ram=ngram_ram,
    )
    lm_head = kld_utils.find_lm_head(model)
    ngram_mode = _effective_ngram_mode(ngram_ram)
    log(
        f"public kld: golden={golden_dir} docs={len(all_ids)}/{ref.n_docs} "
        f"max_doc_tokens={max_tok} excluded={excluded} kv={'q' + str(kv_bits) if kv_bits else 'fp16'} "
        f"recurrent=fp32 ngram_mode={ngram_mode}",
        "public-kld",
    )
    try:
        summary = kld_utils.score_docs_kld(
            model,
            lm_head,
            ref,
            all_ids,
            cache,
            device=device,
            chunk_rows=chunk_rows,
            prefill_chunk=prefill_chunk,
            valid_vocab=valid_vocab,
        )
    finally:
        del lm_head, model, cache, config
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    kl = summary.pop("kld", None)
    if kl is None:
        kl = {k: summary.pop(k) for k in ("mean", "median", "p99", "p99_9", "max") if k in summary}
    report = {
        "label": label or Path(model_dir).resolve().name,
        "model_dir": str(model_dir),
        "golden_dir": golden_dir,
        "positions": int(summary.get("positions", 0)),
        "kld": {
            "mean": kl.get("mean"),
            "median": kl.get("median"),
            "p99": kl.get("p99"),
            "p99_9": kl.get("p99_9"),
            "max": kl.get("max"),
        },
        "top1_agreement": summary.get("top1_agreement"),
        "ppl": summary.get("ppl"),
        "_meta": {
            "docs_scored": len(all_ids),
            "of_docs": ref.n_docs,
            "excluded_max_tokens_docs": excluded,
            "max_tokens_filter": int(max_tokens),
            "kv_protocol": f"quant q{kv_bits} KV" if kv_bits else "fp16 KV",
            "recurrent_dtype": "fp32",
            "ngram_mode": ngram_mode,
            "valid_vocab": valid_vocab,
            "sec": round(time.time() - t0, 1),
        },
    }
    if out_path:
        atomic_write_text(out_path, json.dumps(report, indent=1))
    log(
        f"public kld done: positions={report['positions']} mean={report['kld']['mean']} "
        f"p99.9={report['kld']['p99_9']} top1={report['top1_agreement']} "
        f"sec={report['_meta']['sec']}",
        "public-kld",
    )
    return report


# ---------------------------------------------------------------------------------------------
# Model card
# ---------------------------------------------------------------------------------------------


def write_model_card(out_path: str | Path, title: str, payload: dict) -> None:
    out_path = Path(out_path)
    atomic_write_text(out_path.with_suffix(".json"), json.dumps(payload, indent=1))
    md = [f"# {title}", ""]
    for section, content in payload.items():
        if section.startswith("_"):
            continue
        md.append(f"## {section}")
        md.append("")
        if isinstance(content, dict):
            md.append("| key | value |")
            md.append("|---|---|")
            for k, v in content.items():
                if isinstance(v, (dict, list)):
                    v = "`" + json.dumps(v) + "`"
                md.append(f"| {k} | {v} |")
        else:
            md.append(str(content))
        md.append("")
    atomic_write_text(out_path.with_suffix(".md"), "\n".join(md))


# ---------------------------------------------------------------------------------------------
# Task runner + CLI
# ---------------------------------------------------------------------------------------------


def run_tasks(args) -> dict:
    import torch

    tasks = [t.strip() for t in str(args.tasks).split(",") if t.strip()]
    if not tasks:
        raise ValueError(f"--tasks must be non-empty; valid tasks: {list(VALID_TASKS)}")
    unknown = [t for t in tasks if t not in VALID_TASKS]
    if unknown:
        raise ValueError(f"unknown eval task(s): {unknown}; valid tasks: {list(VALID_TASKS)}")
    if "parity" in tasks and not args.parity_hf:
        raise ValueError("--parity-hf is required when 'parity' task is requested")
    trust_remote_code = bool(getattr(args, "trust_remote_code", False))
    raw_padded = bool(getattr(args, "raw_padded_vocab", False))
    eval_dir = Path(args.eval_dir)
    result = {
        "label": args.label or Path(args.model_dir).resolve().name,
        "model_dir": str(args.model_dir),
        "tasks": sorted(tasks),
        "runtime": {"gdn_recurrent_dtype": "fp32", "attention_kv_quant": [4, 8]},
    }
    t0 = time.time()
    tok_hf = load_hf_tokenizer(args.model_dir, trust_remote_code=trust_remote_code)
    valid_vocab = (
        None
        if raw_padded
        else (getattr(args, "valid_vocab", None) or kld_utils.resolve_valid_vocab(tokenizer=tok_hf))
    )
    need_gen = bool(set(tasks) & {"micro", "cap50"})
    need_speed = "speed" in tasks
    need_metrics = bool(set(tasks) & {"ppl", "parity"})

    config = model = tokenizer = cache = None
    if need_metrics:
        config, model, tokenizer, cache = load_exl3(
            args.model_dir,
            args.device,
            max_num_tokens=args.max_num_tokens,
            use_cache=False,
        )
        result["gdn_recurrent_dtype"] = "fp32_requested"
    if "ppl" in tasks:
        result["ppl"] = eval_ppl(
            model,
            tok_hf,
            eval_dir,
            n_chunks=args.chunks,
            device=args.device,
            valid_vocab=valid_vocab,
        )
        result["matched16_wt2_ppl"] = result["ppl"]["wt2"]["ppl16"]
        result["matched16_code_ppl"] = result["ppl"]["code"]["ppl16"]
    if "parity" in tasks:
        hf_res = eval_ppl_hf(
            args.parity_hf,
            eval_dir,
            n_chunks=args.parity_chunks,
            trust_remote_code=trust_remote_code,
            device=args.device,
            valid_vocab=valid_vocab,
        )
        exl_res = eval_ppl(
            model,
            tok_hf,
            eval_dir,
            n_chunks=args.parity_chunks,
            device=args.device,
            valid_vocab=valid_vocab,
        )
        deltas = {}
        for k in ("wt2", "code"):
            d = (exl_res[k]["ppl16"] - hf_res[k]["ppl"]) / hf_res[k]["ppl"]
            deltas[k] = {
                "exl3_ppl": exl_res[k]["ppl16"],
                "hf_ppl": hf_res[k]["ppl"],
                "rel_delta": round(d, 6),
                "pass_lt_0.5pct": abs(d) < 0.005,
            }
        result["parity"] = {
            "hf": hf_res,
            "exl3": exl_res,
            "deltas": deltas,
            "passed": all(v["pass_lt_0.5pct"] for v in deltas.values()),
        }
    if need_metrics:
        del model, cache, config, tokenizer
        torch.cuda.empty_cache()
        model = None

    if need_gen:
        config, model, tokenizer, cache = load_exl3(
            args.model_dir,
            args.device,
            max_num_tokens=args.max_num_tokens,
            use_cache=True,
        )
        tokenizer.hf_tokenizer = tok_hf
        result["gdn_recurrent_dtype"] = "fp32_requested"
        gen = make_generator(model, tokenizer, cache)
        if "micro" in tasks:
            result.update(eval_micro(gen, tokenizer, trust_remote_code=trust_remote_code))
        if "cap50" in tasks:
            result.update(
                eval_cap50(gen, tokenizer, Path(args.cap_json), trust_remote_code=trust_remote_code)
            )
        del gen, cache, model, config, tokenizer
        torch.cuda.empty_cache()

    explicit_vv = getattr(args, "valid_vocab", None)
    if "kld256" in tasks:
        r = eval_public_kld(
            args.model_dir,
            args.golden_256,
            args.score_py,
            out_path=str(Path(args.out_dir) / "kld_256.json") if args.out_dir else None,
            label=result["label"],
            max_tokens=0,
            max_docs=args.max_docs,
            kv_bits=args.kld_kv_bits,
            device=args.device,
            valid_vocab=_golden_valid_vocab(args.golden_256, explicit_vv, raw_padded),
        )
        result["kld_256"] = r
    if "kld574" in tasks:
        r = eval_public_kld(
            args.model_dir,
            args.golden_574,
            args.score_py,
            out_path=str(Path(args.out_dir) / "kld_574.json") if args.out_dir else None,
            label=result["label"],
            max_tokens=args.kld574_max_tokens,
            max_docs=args.max_docs,
            kv_bits=args.kld_kv_bits,
            device=args.device,
            valid_vocab=_golden_valid_vocab(args.golden_574, explicit_vv, raw_padded),
        )
        result["kld_574"] = r
    if "kldheld" in tasks:
        if not args.golden_heldout:
            raise ValueError("--golden-heldout required for kldheld task")
        r = eval_public_kld(
            args.model_dir,
            args.golden_heldout,
            args.score_py,
            out_path=str(Path(args.out_dir) / "kld_heldout.json") if args.out_dir else None,
            label=result["label"],
            max_tokens=0,
            max_docs=0,
            kv_bits=args.kld_kv_bits,
            device=args.device,
            valid_vocab=_golden_valid_vocab(args.golden_heldout, explicit_vv, raw_padded),
        )
        result["kld_heldout"] = r
    if need_speed:
        modes = [m.strip() for m in str(args.speed_ngram_modes or "").split(",") if m.strip()]
        result["speed"] = run_speed_kv(
            args.model_dir,
            eval_dir,
            kv_bits_list=(8, 4),
            device=args.device,
            prompt_tokens=args.speed_prompt_tokens,
            gen_tokens=args.speed_gen_tokens,
            ngram_modes=modes or None,
            trust_remote_code=trust_remote_code,
        )
    result["total_sec"] = round(time.time() - t0, 1)
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Unified EXL3 evaluation suite")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--tasks", default="ppl,micro,cap50,kld256,kld574,speed")
    ap.add_argument("--out", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--label", default=None)
    ap.add_argument(
        "--eval-dir",
        default="experiments/eval_data",
        help="directory containing wt2_eval.txt and code_eval.txt (required for ppl)",
    )
    ap.add_argument(
        "--cap-json",
        default="experiments/eval_cap50.json",
        help="path to cap50 prompt JSON (required for cap50)",
    )
    ap.add_argument(
        "--golden-256",
        default=os.environ.get("HYBRID_PTQ_GOLDEN_256", "./challenge/golden/public_256_fix"),
    )
    ap.add_argument(
        "--golden-574", default=os.environ.get("HYBRID_PTQ_GOLDEN_574", "./challenge/golden/public")
    )
    ap.add_argument(
        "--golden-heldout",
        default=None,
        help="held-out Qwen4 golden (radiance-kld-top-1 format) for kldheld task",
    )
    ap.add_argument(
        "--score-py", default=os.environ.get("HYBRID_PTQ_SCORE_PY", "./challenge/tools/score.py")
    )
    ap.add_argument("--kld574-max-tokens", type=int, default=8192)
    ap.add_argument("--kld-kv-bits", type=int, default=0)
    ap.add_argument("--chunks", type=int, default=16)
    ap.add_argument("--max-num-tokens", type=int, default=8192)
    ap.add_argument("--parity-hf", default=None)
    ap.add_argument("--parity-chunks", type=int, default=1)
    ap.add_argument("--max-docs", type=int, default=0)
    ap.add_argument("--speed-prompt-tokens", type=int, default=4000)
    ap.add_argument("--speed-gen-tokens", type=int, default=512)
    ap.add_argument(
        "--speed-ngram-modes",
        default="",
        help="optional comma list ram,disk for PLE n-gram placement speed comparison",
    )
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument(
        "--valid-vocab",
        type=int,
        default=None,
        help="explicit non-padded vocab size for masking trailing padded logit columns",
    )
    ap.add_argument(
        "--raw-padded-vocab",
        action="store_true",
        default=False,
        help="score over all raw padded vocab columns (e.g. 248320) to match external challenge score.py",
    )
    ap.add_argument(
        "--trust-remote-code",
        action="store_true",
        default=False,
        help="allow executing custom tokenizer/model code from model-dir (audit repo first)",
    )
    args = ap.parse_args(argv)
    res = run_tasks(args)
    print(json.dumps(res, indent=1))
    if args.out:
        atomic_write_text(args.out, json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
