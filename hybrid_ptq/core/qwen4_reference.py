"""Qwen4-35B-A3B clean BF16/FP16 teacher streaming + held-out KLD reference golden.

ExLlamaV3 v1.7.6 loads the 113.6 GB Qwen4 checkpoint one top-level module at a time;
we stream it unquantized through every decoder block (with the prepared 8-bit PLE
n-gram sidecar held in host RAM) and collect final hidden states, then score them
through the unquantized lm_head in row chunks.  No quantized weights or X_q enter the
reference.  The golden directory matches the challenge ``radiance-kld-top-1`` format
so the existing 513-cell KLD scorer in ``kld_utils.py`` / ``score.py`` can score any
candidate EXL3 checkpoint against it.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - minimal CPU wheel install without torch
    torch = None  # type: ignore[assignment]

from .atomic_io import _fsync_path, atomic_write_bytes, atomic_write_text
from .kld_utils import mask_padded_vocab


def log(msg: str, prefix: str = "qwen4-ref") -> None:
    print(f"[{prefix} {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_stream_config(hf_dir: str, ngram_file: str | None = None):
    from exllamav3 import Config

    config = Config.from_directory(str(hf_dir))
    config.infer_params.packed_fp16_source = True
    config.infer_params.ngram_stream_from_disk = False
    if ngram_file:
        config.stc.add_tensor_files(str(ngram_file), warn_if_override=False)
    return config


def stream_final_hidden(
    hf_dir: str,
    ngram_file: str,
    token_rows: list[torch.Tensor],
    device: int = 0,
    log_every: int = 5,
) -> list[torch.Tensor]:
    """Run unquantized ExLlamaV3 Qwen4 trunk over equal-length token rows; return CPU hidden rows."""
    from exllamav3 import Model
    from exllamav3.util.memory import malloc_trim

    config = load_stream_config(hf_dir, ngram_file)
    old_ngram_stream = getattr(config.infer_params, "ngram_stream_from_disk", None)
    model = Model.from_config(config)
    hidden_idx = int(model.logit_layer_idx)
    t0 = time.time()
    state = [r.long().cpu().view(1, -1).contiguous() for r in token_rows]
    original_ids = [r.long().cpu().view(1, -1).contiguous() for r in token_rows]
    preserve: list[dict] = [{} for _ in state]
    log(
        f"streaming {len(model.modules) - 1} modules for {len(state)} rows x {state[0].shape[1]} tokens"
    )
    try:
        for idx in range(hidden_idx):
            module = model.modules[idx]
            t_mod = time.time()
            defer = module.can_defer_load()
            if defer:
                config.stc.begin_deferred_load()
            try:
                with torch.inference_mode():
                    module.load(
                        torch.device("cpu")
                        if module.caps.get("prefer_cpu")
                        else torch.device(f"cuda:{device}")
                    )
            finally:
                if defer:
                    config.stc.end_deferred_load()
            try:
                with torch.inference_mode():
                    for ri in range(len(state)):
                        params = {
                            "attn_mode": "flash_attn_nc",
                            "input_ids": original_ids[ri],
                            "quant_preserve": dict(preserve[ri]),
                        }
                        x = module.prepare_for_device(state[ri], params)
                        y = module.forward(x, params)
                        state[ri] = y.detach().cpu()
                        preserve[ri] = params.get("quant_preserve", preserve[ri])
                        del y, x
            finally:
                module.unload()
                config.stc.close()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                malloc_trim()
            if (idx + 1) % log_every == 0 or idx == hidden_idx - 1:
                log(
                    f"hidden {idx + 1}/{hidden_idx} {module.key} {time.time() - t_mod:.1f}s "
                    f"(elapsed {time.time() - t0:.0f}s)"
                )
    finally:
        config.stc.close()
        if old_ngram_stream is not None:
            config.infer_params.ngram_stream_from_disk = old_ngram_stream
    return [s[0] for s in state]


def build_lm_head(hf_dir: str, device: int = 0):
    from exllamav3 import Model

    config = load_stream_config(hf_dir, None)
    model = Model.from_config(config)
    lm_head = model.modules[model.logit_layer_idx]
    if getattr(lm_head, "key", None) != "lm_head":
        raise ValueError(f"unexpected logit module {getattr(lm_head, 'key', None)!r}")
    defer = lm_head.can_defer_load()
    if defer:
        config.stc.begin_deferred_load()
    try:
        lm_head.load(torch.device(f"cuda:{device}"))
    finally:
        if defer:
            config.stc.end_deferred_load()
    config.stc.close()
    return config, lm_head


def score_hidden_to_logits(lm_head, hidden: torch.Tensor, device: int = 0, chunk_rows: int = 64):
    """Yield (start, logits_f32_on_device) for hidden [T, hidden] (only needed positions)."""
    T, H = hidden.shape
    for a in range(0, T, chunk_rows):
        b = min(a + chunk_rows, T)
        h = hidden[a:b].to(torch.half).unsqueeze(0).to(f"cuda:{device}")
        with torch.inference_mode():
            logits = lm_head.forward(h, {"reconstruct": False})
        if logits.dim() == 3:
            logits = logits[0]
        yield a, logits.float()
        del h, logits


def build_heldout_docs(
    eval_dir: str | Path,
    tokenizer_hf,
    n_docs_per: int = 8,
    doc_tokens: int = 512,
    score_from: int = 64,
    start_offset: int = 16384,
):
    docs = []
    for source, fname in (("heldout-wt2", "wt2_eval.txt"), ("heldout-code", "code_eval.txt")):
        text = (Path(eval_dir) / fname).read_text(encoding="utf-8")
        ids = tokenizer_hf(text, add_special_tokens=False)["input_ids"]
        ids = torch.as_tensor(ids, dtype=torch.long)
        need = int(start_offset) + int(n_docs_per) * int(doc_tokens)
        if ids.numel() < need:
            raise RuntimeError(f"{fname}: need {need} tokens, only {ids.numel()}")
        for di in range(n_docs_per):
            a = int(start_offset) + di * int(doc_tokens)
            toks = ids[a : a + doc_tokens].contiguous()
            docs.append(
                {
                    "source": source,
                    "tokens": toks,
                    "score_from": int(score_from),
                    "doc_tokens": int(doc_tokens),
                }
            )
    return docs


def write_kld_golden(
    out_dir: str | Path,
    docs: list[dict],
    hidden_rows: list[torch.Tensor],
    lm_head,
    n_vocab: int | None = None,
    top: int = 512,
    device: int = 0,
    chunk_rows: int = 32,
    valid_vocab: int | None = None,
) -> dict:
    """Write radiance-kld-top-1 golden atomically from hidden rows and unquantized lm_head."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if len(docs) != len(hidden_rows):
        raise ValueError(f"docs length ({len(docs)}) != hidden_rows length ({len(hidden_rows)})")
    if n_vocab is None:
        n_vocab = int(getattr(lm_head, "out_features", 0) or 248320)
    doc_rows = []
    row_offsets = []
    total_rows = 0
    for doc in docs:
        T = int(doc["tokens"].numel())
        sf = int(doc["score_from"])
        n_rows = T - 1 - sf
        if n_rows <= 0:
            raise ValueError(f"doc has no scored rows: T={T} score_from={sf}")
        row_offsets.append(total_rows)
        total_rows += n_rows
        doc_rows.append(
            {
                "tokens": T,
                "score_from": sf,
                "row0": total_rows - n_rows,
                "source": str(doc["source"]),
                "n_rows": n_rows,
            }
        )

    all_tokens = np.concatenate([doc["tokens"].numpy().astype(np.int32) for doc in docs])
    atomic_write_bytes(out_dir / "tokens.i32", all_tokens.tobytes())

    fd_top, tmp_top = tempfile.mkstemp(prefix=".top.bin.", suffix=".tmp", dir=str(out_dir))
    os.close(fd_top)
    fd_rows, tmp_rows = tempfile.mkstemp(prefix=".rows.f32.", suffix=".tmp", dir=str(out_dir))
    os.close(fd_rows)
    head = None
    rows = None
    try:
        head = np.memmap(
            tmp_top,
            dtype=np.dtype([("id", "<i4"), ("lp", "<f4")]),
            mode="w+",
            shape=(total_rows, int(top)),
        )
        rows = np.memmap(tmp_rows, dtype=np.float32, mode="w+", shape=(total_rows, 3))
        gen = np.ones((total_rows,), dtype=np.uint8)
        atomic_write_bytes(out_dir / "gen.u8", gen.tobytes())

        t0 = time.time()
        cursor = 0
        for di, (doc, hidden) in enumerate(zip(docs, hidden_rows, strict=False)):
            T = int(doc["tokens"].numel())
            sf = int(doc["score_from"])
            toks = doc["tokens"].numpy().astype(np.int64)
            hidden = hidden[sf : T - 1].contiguous()  # positions sf .. T-2 predict sf+1 .. T-1
            for a, logits in score_hidden_to_logits(
                lm_head, hidden, device=device, chunk_rows=chunk_rows
            ):
                b = min(a + chunk_rows, hidden.shape[0])
                n = b - a
                logits64 = mask_padded_vocab(logits.double(), valid_vocab)
                logz = torch.logsumexp(logits64, dim=-1)
                vals, idx = torch.topk(logits64, int(top), dim=-1)
                lp = (vals - logz[:, None]).float()
                # Exact tail log-prob: logsumexp over all non-top-512 cells minus logZ.
                rem = logits64.clone()
                rem.scatter_(1, idx, float("-inf"))
                tail_logp = torch.logsumexp(rem, dim=-1) - logz
                tail_p = torch.exp(tail_logp).clamp_min(0.0).float()
                nxt = torch.from_numpy(toks[sf + 1 + a : sf + 1 + b]).long().to(logits.device)
                nll = -(logits64.gather(1, nxt[:, None]).squeeze(1) - logz).float()
                h_view = head[cursor : cursor + n]
                h_view["id"] = idx.to(torch.int32).cpu().numpy()
                h_view["lp"] = lp.cpu().numpy()
                rows[cursor : cursor + n, 0] = nll.cpu().numpy()
                rows[cursor : cursor + n, 1] = 0.0
                rows[cursor : cursor + n, 2] = tail_p.cpu().numpy()
                cursor += n
                del logits, logits64, logz, vals, idx, lp, rem, tail_logp, tail_p, nxt, nll
            if (di + 1) % 4 == 0 or di == len(docs) - 1:
                log(f"golden {di + 1}/{len(docs)} rows={cursor} ({time.time() - t0:.1f}s)")
        if cursor != total_rows:
            raise RuntimeError(f"wrote {cursor} golden rows, expected {total_rows}")
        head.flush()
        rows.flush()
        for mm in (head, rows):
            m = getattr(mm, "_mmap", None)
            if m is not None:
                m.close()
        del head, rows
        head = rows = None
        gc.collect()
        _fsync_path(tmp_top)
        _fsync_path(tmp_rows)
        os.replace(tmp_top, out_dir / "top.bin")
        os.replace(tmp_rows, out_dir / "rows.f32")
    except Exception:
        for mm in (head, rows):
            if mm is not None:
                m = getattr(mm, "_mmap", None)
                if m is not None:
                    try:
                        m.close()
                    except OSError:
                        pass
        head = rows = None
        gc.collect()
        for tmp in (tmp_top, tmp_rows):
            try:
                os.unlink(tmp)
            except OSError:
                pass
        raise
    meta = {
        "format": "radiance-kld-top-1",
        "top": int(top),
        "n_vocab": int(n_vocab),
        "valid_vocab": valid_vocab,
        "rows": int(total_rows),
        "docs": [{k: v for k, v in d.items() if k != "n_rows"} for d in doc_rows],
        "note": "Held-out eval_data slice; unquantized ExLlamaV3 FP16 trunk hidden states + lm_head",
    }
    atomic_write_text(out_dir / "kld.json", json.dumps(meta, indent=1))
    log(
        f"wrote golden {out_dir}: docs={len(docs)} rows={total_rows} vocab={n_vocab} "
        f"tokens={int(all_tokens.size)}"
    )
    return meta


def build_golden(
    hf_dir: str,
    ngram_file: str,
    eval_dir: str,
    out_dir: str,
    n_docs_per: int = 8,
    doc_tokens: int = 512,
    score_from: int = 64,
    start_offset: int = 16384,
    top: int = 512,
    device: int = 0,
    trust_remote_code: bool = False,
    valid_vocab: int | None = None,
) -> dict:
    from transformers import AutoTokenizer

    t0 = time.time()
    try:
        tok = AutoTokenizer.from_pretrained(  # nosec B615
            hf_dir, trust_remote_code=bool(trust_remote_code)
        )
    except Exception as exc:
        if not trust_remote_code:
            raise ValueError(
                f"failed to load tokenizer from {hf_dir} with trust_remote_code=False ({exc}); "
                "if this model uses custom tokenizer code (e.g. Qwen4), audit the repo and "
                "re-run with --trust-remote-code"
            ) from exc
        raise
    docs = build_heldout_docs(
        eval_dir,
        tok,
        n_docs_per=n_docs_per,
        doc_tokens=doc_tokens,
        score_from=score_from,
        start_offset=start_offset,
    )
    log(f"built {len(docs)} held-out docs x {doc_tokens} tokens (score_from={score_from})")
    hidden_rows = stream_final_hidden(
        hf_dir, ngram_file, [d["tokens"] for d in docs], device=device
    )
    config, lm_head = build_lm_head(hf_dir, device=device)
    vocab_size = int(
        getattr(lm_head, "out_features", 0)
        or getattr(config, "vocab_size", 0)
        or getattr(getattr(config, "text_config", None), "vocab_size", 0)
        or 248320
    )
    try:
        meta = write_kld_golden(
            out_dir,
            docs,
            hidden_rows,
            lm_head,
            n_vocab=vocab_size,
            top=top,
            device=device,
            valid_vocab=valid_vocab,
        )
    finally:
        lm_head.unload()
        config.stc.close()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    meta["elapsed_sec"] = round(time.time() - t0, 1)
    meta_path = Path(out_dir) / "build_meta.json"
    atomic_write_text(meta_path, json.dumps(meta, indent=1))
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Qwen4 clean teacher reference generation")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("build-golden")
    g.add_argument("--hf-dir", required=True)
    g.add_argument("--ngram-file", required=True)
    g.add_argument("--eval-dir", required=True)
    g.add_argument("--out-dir", required=True)
    g.add_argument("--n-docs-per", type=int, default=8)
    g.add_argument("--doc-tokens", type=int, default=512)
    g.add_argument("--score-from", type=int, default=64)
    g.add_argument("--start-offset", type=int, default=16384)
    g.add_argument("--top", type=int, default=512)
    g.add_argument("--device", type=int, default=0)
    g.add_argument("--valid-vocab", type=int, default=None)
    g.add_argument("--raw-padded-vocab", action="store_true", default=False)
    g.add_argument(
        "--trust-remote-code",
        action="store_true",
        default=False,
        help="allow executing custom tokenizer code from hf-dir (audit repo first)",
    )
    args = ap.parse_args(argv)
    if args.cmd == "build-golden":
        res = build_golden(
            args.hf_dir,
            args.ngram_file,
            args.eval_dir,
            args.out_dir,
            n_docs_per=args.n_docs_per,
            doc_tokens=args.doc_tokens,
            score_from=args.score_from,
            start_offset=args.start_offset,
            top=args.top,
            device=args.device,
            trust_remote_code=bool(args.trust_remote_code),
            valid_vocab=None if args.raw_padded_vocab else args.valid_vocab,
        )
        print(json.dumps(res, indent=1))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
