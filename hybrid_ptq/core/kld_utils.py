"""Shared challenge 513-cell KLD scoring utilities for EXL3 models on a 24 GB GPU."""

from __future__ import annotations

import importlib.util
import os
import time

import numpy as np


def mask_padded_vocab(logits, valid_vocab: int | None):
    """Mask padded trailing vocab columns ``[valid_vocab:]`` to ``-inf`` before softmax/argmax.

    When ``valid_vocab`` is ``None`` or ``>= logits.shape[-1]``, returns ``logits`` unchanged.
    """
    if valid_vocab is None:
        return logits
    v_valid = int(valid_vocab)
    if v_valid <= 0:
        raise ValueError(f"valid_vocab must be > 0, got {valid_vocab!r}")
    if v_valid >= int(logits.shape[-1]):
        return logits
    masked = logits.clone()
    masked[..., v_valid:] = float("-inf")
    return masked


def resolve_valid_vocab(
    model_dir_or_cfg=None, tokenizer=None, vocab_size: int | None = None
) -> int | None:
    """Resolve effective non-padded vocabulary size if strictly smaller than ``vocab_size``."""
    v_tok = None
    if tokenizer is not None:
        try:
            v_tok = int(len(tokenizer))
        except (TypeError, ValueError, RuntimeError):
            v_tok = None
    if v_tok is None and isinstance(model_dir_or_cfg, dict):
        tc = (
            model_dir_or_cfg.get("text_config")
            if isinstance(model_dir_or_cfg.get("text_config"), dict)
            else model_dir_or_cfg
        )
        for k in ("valid_vocab_size", "tokenizer_vocab_size"):
            if isinstance(tc, dict) and tc.get(k):
                v_tok = int(tc[k])
                break
    if v_tok is not None and v_tok > 0:
        if vocab_size is None or v_tok < int(vocab_size):
            return v_tok
    return None


def log(prefix: str, msg: str) -> None:
    print(f"[{prefix} {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_score_module(score_py: str):
    from pathlib import Path

    p = Path(score_py)
    if not p.is_file():
        raise FileNotFoundError(f"score module not found: {score_py}")
    spec = importlib.util.spec_from_file_location("challenge_score", str(p))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load Python module spec from {score_py}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def round_up_page(n: int, page: int = 256) -> int:
    return ((int(n) + page - 1) // page) * page


def find_lm_head(model):
    for m in model.modules:
        if getattr(m, "key", "").endswith("lm_head"):
            return m
    raise RuntimeError("lm_head module not found")


def load_model_with_cache(
    model_dir: str,
    max_tokens: int,
    kv_bits: int = 0,
    device: str = "cuda:0",
    ngram_ram: bool | None = None,
):
    """Load stock EXL3 model + cache. FP32 GDN recurrent state ALWAYS; optional attention KV quant."""
    import torch
    from exllamav3 import Cache, Config, Model
    from exllamav3.cache import CacheLayer_quant

    from . import fp32_state

    old_ngram_stream = os.environ.get("EXL3_NGRAM_STREAM")
    if ngram_ram is not None:
        os.environ["EXL3_NGRAM_STREAM"] = "0" if ngram_ram else "1"
    try:
        config = Config.from_directory(str(model_dir))
        model = Model.from_config(config)
        if kv_bits and kv_bits > 0:
            cache = Cache(
                model,
                max_num_tokens=int(max_tokens),
                max_batch_size=1,
                layer_type=CacheLayer_quant,
                k_bits=int(kv_bits),
                v_bits=int(kv_bits),
                recurrent_dtype=torch.float,
            )
        else:
            cache = Cache(
                model,
                max_num_tokens=int(max_tokens),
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
    fp32_state.assert_exllamav3_cache_fp32(cache, context=str(model_dir))
    return config, model, cache


def _score_hidden_rows(
    lm_head,
    h,
    hidx: np.ndarray,
    ref,
    doc_idx: int,
    jj: np.ndarray,
    chunk_rows: int = 128,
    device: str = "cuda:0",
    valid_vocab: int | None = None,
):
    import torch

    doc = ref.docs[doc_idx]
    sf = int(doc["score_from"])
    r0 = int(doc["row0"])
    doc_tokens = ref.doc_tokens(doc_idx)
    kls, t1s, nqs, nps = [], [], [], []
    for a in range(0, len(jj), chunk_rows):
        b = min(a + chunk_rows, len(jj))
        j_slice = jj[a:b]
        hi = torch.from_numpy(hidx[a:b].astype("int64")).to(device)
        hh = h[hi].to(torch.half)
        logits = lm_head.forward(hh, {"reconstruct": False}).float()
        logits = mask_padded_vocab(logits, valid_vocab)
        rows = r0 + j_slice.astype("int64")
        head = ref.head[rows]
        ids = torch.from_numpy(np.asarray(head["id"], dtype=np.int64)).to(device)
        lp = torch.from_numpy(np.asarray(head["lp"], dtype=np.float32)).to(device)
        p_tail = torch.from_numpy(np.asarray(ref.rows[rows, 2], dtype=np.float32)).to(device)
        nxt = torch.from_numpy(doc_tokens[sf + 1 + j_slice].astype("int64")).to(device)
        if valid_vocab is not None:
            v_lim = int(valid_vocab)
            max_id = int(ids.max().item()) if ids.numel() else -1
            max_nxt = int(nxt.max().item()) if nxt.numel() else -1
            if max_id >= v_lim or max_nxt >= v_lim:
                raise ValueError(
                    f"reference golden contains token id >= valid_vocab={v_lim} "
                    f"(max_teacher_id={max_id}, max_target_id={max_nxt}); "
                    "do not mix an unmasked reference golden with masked student logits "
                    "(pass --raw-padded-vocab or regenerate golden with matching valid_vocab)"
                )
        ref_nll = torch.from_numpy(np.asarray(ref.rows[rows, 0], dtype=np.float32))

        mx = logits.max(dim=-1, keepdim=True).values
        lse = mx + torch.log(torch.exp(logits - mx).sum(dim=-1, keepdim=True))
        lq_head = (logits.gather(1, ids) - lse).double()
        lp_d = lp.double()
        pt_d = p_tail.double()
        p = torch.exp(lp_d)
        q_head = torch.exp(lq_head)
        q_tail = (1.0 - q_head.sum(dim=-1)).clamp_min(np.finfo(np.float64).tiny)
        S = p.sum(dim=-1) + torch.where(pt_d > 0, pt_d, torch.zeros_like(pt_d))
        A = (p * (lp_d - lq_head)).sum(dim=-1)
        pos_tail = pt_d > 0
        tail_term = torch.where(
            pos_tail,
            pt_d * (torch.log(pt_d.clamp_min(np.finfo(np.float64).tiny)) - torch.log(q_tail)),
            torch.zeros_like(pt_d),
        )
        kl = (A + tail_term) / S - torch.log(S)
        top1 = logits.argmax(dim=-1) == ids[:, 0]
        nll_q = -(logits.gather(1, nxt.unsqueeze(1)).squeeze(1) - lse.squeeze(1))
        kls.append(kl.float().cpu())
        t1s.append(top1.cpu())
        nqs.append(nll_q.float().cpu())
        nps.append(ref_nll)
        del hh, logits, ids, lp, p_tail, nxt, mx, lse, lq_head, p, q_head, S, A, kl
    return kls, t1s, nqs, nps


def score_rows_gpu(
    model,
    lm_head,
    ref,
    doc_idx: int,
    j_positions: np.ndarray,
    cache,
    cache_max_len: int,
    state,
    chunk_rows: int = 128,
    prefill_chunk: int = 4096,
    device: str = "cuda:0",
    valid_vocab: int | None = None,
):
    import torch

    doc = ref.docs[doc_idx]
    n = int(doc["tokens"])
    sf = int(doc["score_from"])
    toks_np = ref.doc_tokens(doc_idx).astype("int64")
    kls, t1s, nqs, nps = [], [], [], []
    for p0 in range(0, n, prefill_chunk):
        p1 = min(p0 + prefill_chunk, n)
        chunk = torch.from_numpy(toks_np[p0:p1]).unsqueeze(0).to(device)
        params = {
            "attn_mode": "flash_attn",
            "cache": cache,
            "batch_shape": (1, int(cache_max_len)),
            "past_len": int(p0),
            "recurrent_states": [state],
            "skip_lm_head": True,
            "causal": True,
        }
        h = model.forward(chunk, params)
        if h.dim() == 3:
            h = h[0]
        sel = (j_positions + sf >= p0) & (j_positions + sf < p1)
        if sel.any():
            jj = j_positions[sel]
            hidx = (sf + jj - p0).astype("int64")
            ck, ct, cnq, cnp = _score_hidden_rows(
                lm_head,
                h,
                hidx,
                ref,
                doc_idx,
                jj,
                chunk_rows=chunk_rows,
                device=device,
                valid_vocab=valid_vocab,
            )
            kls.extend(ck)
            t1s.extend(ct)
            nqs.extend(cnq)
            nps.extend(cnp)
        del h, chunk
    torch.cuda.empty_cache()
    return {
        "kl": torch.cat(kls).numpy() if kls else np.zeros(0, np.float32),
        "top1": torch.cat(t1s).numpy().astype(bool) if t1s else np.zeros(0, bool),
        "nll_q": torch.cat(nqs).numpy() if nqs else np.zeros(0, np.float32),
        "nll_p": torch.cat(nps).numpy() if nps else np.zeros(0, np.float32),
        "doc": np.full(len(j_positions), doc_idx, dtype=np.int32),
    }


def summarize_kl(kl: np.ndarray) -> dict:
    if len(kl) == 0:
        return {"positions": 0}
    return {
        "positions": int(len(kl)),
        "mean": float(kl.mean()),
        "median": float(np.median(kl)),
        "p99": float(np.quantile(kl, 0.99)),
        "p99_9": float(np.quantile(kl, 0.999)),
        "max": float(kl.max()),
    }


def score_docs_kld(
    model,
    lm_head,
    ref,
    doc_ids: list[int],
    cache,
    device: str = "cuda:0",
    chunk_rows: int = 128,
    prefill_chunk: int = 4096,
    valid_vocab: int | None = None,
) -> dict:
    """Score a list of golden docs (already loaded model + cache for max token len)."""
    import torch

    kl_parts = []
    t1_parts = []
    nq_parts = []
    np_parts = []
    per_doc = []
    n_pos = 0
    t0 = time.time()
    for _k, di in enumerate(doc_ids):
        doc = ref.docs[di]
        r0 = int(doc["row0"])
        n_rows = int(doc["tokens"]) - 1 - int(doc["score_from"])
        gen = ref.gen[r0 : r0 + n_rows]
        js = np.nonzero(gen)[0]
        if js.size == 0:
            continue
        with torch.inference_mode():
            state = cache.get_new_state()
        try:
            res = score_rows_gpu(
                model,
                lm_head,
                ref,
                di,
                js,
                cache,
                int(cache.max_num_tokens),
                state,
                chunk_rows=chunk_rows,
                prefill_chunk=prefill_chunk,
                device=device,
                valid_vocab=valid_vocab,
            )
        finally:
            with torch.inference_mode():
                cache.release_state(state)
        kl_parts.append(res["kl"])
        t1_parts.append(res["top1"])
        nq_parts.append(res["nll_q"])
        np_parts.append(res["nll_p"])
        per_doc.append(
            {
                "doc": int(di),
                "positions": int(len(res["kl"])),
                "mean": float(res["kl"].mean()) if len(res["kl"]) else 0.0,
                "top1": float(res["top1"].mean()) if len(res["top1"]) else 0.0,
            }
        )
        n_pos += len(js)
    kl = np.concatenate(kl_parts) if kl_parts else np.zeros(0, np.float32)
    if len(kl) == 0:
        raise ValueError(f"score_docs_kld scored 0 positions across {len(doc_ids)} doc(s)")
    t1 = np.concatenate(t1_parts) if t1_parts else np.zeros(0, bool)
    nq = np.concatenate(nq_parts) if nq_parts else np.zeros(0, np.float32)
    np_ = np.concatenate(np_parts) if np_parts else np.zeros(0, np.float32)
    summary = summarize_kl(kl)
    summary["top1_agreement"] = float(t1.mean()) if len(t1) else None
    if len(nq):
        summary["ppl"] = {
            "candidate": float(np.exp(float(nq.astype(np.float64).mean()))),
            "reference": float(np.exp(float(np_.astype(np.float64).mean()))),
            "ratio": float(
                np.exp(float(nq.astype(np.float64).mean() - np_.astype(np.float64).mean()))
            ),
        }
    summary["docs"] = len(doc_ids)
    summary["per_doc"] = per_doc
    summary["sec"] = round(time.time() - t0, 1)
    return summary


def select_probe_docs(
    ref, n_docs: int = 32, min_tokens: int = 128, max_tokens: int = 1536
) -> list[int]:
    """Deterministic probe doc selection: spread across sources within token bounds."""
    cands = []
    for i, doc in enumerate(ref.docs):
        tok = int(doc["tokens"])
        if min_tokens <= tok <= max_tokens:
            cands.append(i)
    if len(cands) < n_docs:
        cands = [i for i, doc in enumerate(ref.docs) if int(doc["tokens"]) <= max_tokens]
    if len(cands) < n_docs:
        cands = list(range(ref.n_docs))
    # evenly strided deterministic selection
    if len(cands) > n_docs:
        step = len(cands) / float(n_docs)
        cands = [cands[int(i * step)] for i in range(n_docs)]
    return cands[:n_docs]
