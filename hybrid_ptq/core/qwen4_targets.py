"""Generate clean Qwen4 teacher top-k targets for OnQ recovery.

Uses the same clean unquantized ExLlamaV3 streaming path as the held-out reference:
every 113.6 GB source layer is loaded once, the entire selected token batch is advanced
through it unquantized (with the prepared 8-bit PLE n-gram sidecar in host RAM), and
final hidden states are projected through the unquantized lm_head in row chunks.
Training/eval token ids, segment boundaries, domains, sources and gen_mask are taken
from the existing Phase 2 payload layout so the trainer/gate interface is unchanged.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from collections import defaultdict

from .atomic_io import atomic_torch_save
from .kld_utils import mask_padded_vocab
from .qwen4_reference import build_lm_head, log, score_hidden_to_logits, stream_final_hidden


def select_segments(
    payload: dict, max_tokens: int | None = None, max_segments: int | None = None, seed: int = 1234
) -> list[int]:
    """Deterministic round-robin balanced subset across sorted domains (order-preserving).

    Note: ``seed`` is retained for API compatibility; selection is strictly deterministic
    round-robin by sorted domain name and original segment order without random shuffling.
    """
    _ = seed
    if max_tokens is not None and int(max_tokens) <= 0:
        raise ValueError(f"max_tokens must be > 0, got {max_tokens}")
    if max_segments is not None and int(max_segments) <= 0:
        raise ValueError(f"max_segments must be > 0, got {max_segments}")
    lens = payload["seg_lens"]
    domains = payload["seg_domains"]
    by_dom = defaultdict(list)
    for i, d in enumerate(domains):
        by_dom[d].append(i)
    selected = []
    used = 0
    pos = {d: 0 for d in by_dom}
    domains_sorted = sorted(by_dom)
    while True:
        progressed = False
        for d in domains_sorted:
            if pos[d] >= len(by_dom[d]):
                continue
            idx = by_dom[d][pos[d]]
            L = int(lens[idx])
            if max_tokens is not None and used + L > int(max_tokens):
                pos[d] += 1
                continue
            if max_segments is not None and len(selected) >= int(max_segments):
                break
            pos[d] += 1
            selected.append(idx)
            used += L
            progressed = True
        if not progressed:
            break
        if max_segments is not None and len(selected) >= int(max_segments):
            break
    return sorted(selected)


def build_targets(
    hf_dir: str,
    ngram_file: str,
    in_pt: str,
    out_pt: str,
    topk: int = 64,
    max_tokens: int | None = None,
    max_segments: int | None = None,
    device: int = 0,
    valid_vocab: int | None = None,
) -> dict:
    import torch
    import torch.nn.functional as F

    t0 = time.time()
    payload = torch.load(in_pt, map_location="cpu", weights_only=True)
    sel = select_segments(payload, max_tokens=max_tokens, max_segments=max_segments)
    if not sel:
        raise RuntimeError(f"no segments selected from {in_pt}")
    ids = payload["input_ids"].long()
    gen_mask = payload["gen_mask"].to(torch.uint8)
    src_doc_ids = payload.get("doc_ids")
    offs = []
    o = 0
    for L in payload["seg_lens"]:
        offs.append(o)
        o += int(L)
    rows = []
    seg_lens = []
    seg_domains = []
    seg_sources = []
    doc_ids = []
    content_hashes = []
    masks = []
    for i in sel:
        a = offs[i]
        b = a + int(payload["seg_lens"][i])
        row_ids = ids[a:b].contiguous()
        rows.append(row_ids)
        seg_lens.append(int(b - a))
        dom = payload["seg_domains"][i]
        src = payload["seg_sources"][i]
        seg_domains.append(dom)
        seg_sources.append(src)
        h = hashlib.sha256(row_ids.to(torch.int64).cpu().numpy().tobytes()).hexdigest()
        content_hashes.append(h)
        if src_doc_ids is not None and i < len(src_doc_ids) and src_doc_ids[i] is not None:
            doc_ids.append(str(src_doc_ids[i]))
        else:
            doc_ids.append(f"{dom}:{src}:sha256:{h[:16]}")
        masks.append(gen_mask[a:b].clone())
    total_tokens = sum(seg_lens)
    log(
        f"selected {len(sel)}/{len(payload['seg_lens'])} segs, {total_tokens} tokens, "
        f"domains={ {d: sum(L for L, dd in zip(seg_lens, seg_domains, strict=False) if dd == d) for d in sorted(set(seg_domains))} }"
    )
    hidden_rows = stream_final_hidden(hf_dir, ngram_file, rows, device=device)
    config, lm_head = build_lm_head(hf_dir, device=device)
    idxs, logps, tails = [], [], []
    try:
        t1 = time.time()
        done = 0
        for ri, (row, hidden) in enumerate(zip(rows, hidden_rows, strict=False)):
            T = int(row.numel())
            row_idx = torch.empty((T, int(topk)), dtype=torch.int32)
            row_lp = torch.empty((T, int(topk)), dtype=torch.float16)
            row_tail = torch.empty((T,), dtype=torch.float32)
            for a, logits in score_hidden_to_logits(lm_head, hidden, device=device, chunk_rows=64):
                n = logits.shape[0]
                logits_m = mask_padded_vocab(logits.float(), valid_vocab)
                lp = F.log_softmax(logits_m, dim=-1)
                tl, ti = torch.topk(lp, k=int(topk), dim=-1)
                tail = torch.clamp(1.0 - tl.exp().sum(dim=-1), min=1e-9)
                row_idx[a : a + n] = ti.to(torch.int32).cpu()
                row_lp[a : a + n] = tl.to(torch.float16).cpu()
                row_tail[a : a + n] = tail.to(torch.float32).cpu()
                del logits, logits_m, lp, tl, ti, tail
            idxs.append(row_idx)
            logps.append(row_lp)
            tails.append(row_tail)
            done += T
            if (ri + 1) % 4 == 0 or ri == len(rows) - 1:
                log(f"targets {ri + 1}/{len(rows)} tokens={done} ({time.time() - t1:.1f}s)")
    finally:
        lm_head.unload()
        config.stc.close()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    out = {
        "input_ids": torch.cat(rows).to(torch.int32),
        "idx": torch.cat(idxs),
        "logp": torch.cat(logps),
        "tail": torch.cat(tails),
        "gen_mask": torch.cat(masks).to(torch.uint8),
        "seg_lens": seg_lens,
        "seg_domains": seg_domains,
        "seg_sources": seg_sources,
        "doc_ids": doc_ids,
        "content_hashes": content_hashes,
        "topk": int(topk),
        "valid_vocab": valid_vocab,
        "teacher": "qwen4_clean_unquantized_stream",
        "source_payload": str(in_pt),
        "selected_segments": [int(i) for i in sel],
    }
    atomic_torch_save(out, out_pt)
    info = {
        "in_pt": str(in_pt),
        "out_pt": str(out_pt),
        "segments": len(seg_lens),
        "tokens": total_tokens,
        "topk": int(topk),
        "domains": {
            d: [
                sum(1 for dd in seg_domains if dd == d),
                sum(L for L, dd in zip(seg_lens, seg_domains, strict=False) if dd == d),
            ]
            for d in sorted(set(seg_domains))
        },
        "sec": round(time.time() - t0, 1),
    }
    log(f"wrote {out_pt}: {info}")
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Qwen4 teacher top-k target generator")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-targets")
    b.add_argument("--hf-dir", required=True)
    b.add_argument("--ngram-file", required=True)
    b.add_argument("--in-pt", required=True)
    b.add_argument("--out-pt", required=True)
    b.add_argument("--topk", type=int, default=64)
    b.add_argument("--max-tokens", type=int, default=None)
    b.add_argument("--max-segments", type=int, default=None)
    b.add_argument("--device", type=int, default=0)
    b.add_argument("--valid-vocab", type=int, default=None)
    b.add_argument("--raw-padded-vocab", action="store_true", default=False)
    args = ap.parse_args(argv)
    if args.cmd == "build-targets":
        print(
            json.dumps(
                build_targets(
                    args.hf_dir,
                    args.ngram_file,
                    args.in_pt,
                    args.out_pt,
                    topk=args.topk,
                    max_tokens=args.max_tokens,
                    max_segments=args.max_segments,
                    device=args.device,
                    valid_vocab=None if args.raw_padded_vocab else args.valid_vocab,
                ),
                indent=1,
            )
        )
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
