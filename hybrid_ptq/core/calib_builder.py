"""Deterministic 3-way calibration split builder (train / selection / untouched lockbox).

Deduplicates globally by normalized text SHA-256 *before* splitting to guarantee zero
cross-split leakage, stratifies by ``(domain, is_long)`` using SHA-256 keyed ordering
(no stdlib ``random``), enforces ``>= min_long_fraction`` sequences exceeding
``long_token_threshold`` (default ``2051`` tokens for Qwen4 QSA sparse attention), and
optionally packs ``cal_data.safetensors`` via ``calibrate.build_multilength_cal_data``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

from . import calibrate
from .atomic_io import atomic_torch_save, atomic_write_text

_WHITESPACE_RE = re.compile(r"\s+")
_PUBLIC_SOURCE_SPECS: dict[str, tuple[str, str | None, str, str]] = {
    "wikitext": ("Salesforce/wikitext", "wikitext-2-raw-v1", "train", "text"),
    "gsm8k": ("openai/gsm8k", "main", "train", "question_answer"),
}


def normalize_text_for_dedup(text: str) -> str:
    """Normalize line endings, whitespace runs, and case for exact-duplicate detection."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return _WHITESPACE_RE.sub(" ", normalized).strip().lower()


def text_sha256(text: str) -> str:
    """Return SHA-256 hex digest of normalized text."""
    return hashlib.sha256(normalize_text_for_dedup(text).encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _doc_hash(doc: dict[str, Any]) -> str:
    if "text" in doc and doc["text"] is not None:
        return text_sha256(str(doc["text"]))
    if "input_ids" in doc and isinstance(doc["input_ids"], (list, tuple)):
        payload = ",".join(str(int(tok)) for tok in doc["input_ids"])
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
    raise ValueError("each document must contain 'text' or 'input_ids'")


def _sort_key(seed: int, doc_hash: str) -> str:
    return hashlib.sha256(f"{int(seed)}:{doc_hash}".encode()).hexdigest()


def _round_robin_by_domain(items: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    """Interleave items across domains deterministically using SHA-256 sort keys."""
    by_domain: dict[str, list[dict[str, Any]]] = {}
    for doc in items:
        by_domain.setdefault(str(doc.get("domain", "default")), []).append(doc)
    for dom_docs in by_domain.values():
        dom_docs.sort(key=lambda d: _sort_key(seed, str(d["sha256"])))
    domains = sorted(by_domain.keys())
    interleaved: list[dict[str, Any]] = []
    idx = 0
    while True:
        added = False
        for dom in domains:
            bucket = by_domain[dom]
            if idx < len(bucket):
                interleaved.append(bucket[idx])
                added = True
        if not added:
            break
        idx += 1
    return interleaved


def _validate_input_ids(raw_ids: Any, idx: int) -> list[int]:
    if not isinstance(raw_ids, (list, tuple)) or len(raw_ids) == 0:
        raise ValueError(f"doc[{idx}] input_ids must be a non-empty list of token IDs")
    out: list[int] = []
    for tok in raw_ids:
        if isinstance(tok, bool) or not isinstance(tok, int) or tok < 0:
            raise ValueError(f"doc[{idx}] contains invalid token id {tok!r}")
        out.append(tok)
    return out


def assign_disjoint_splits(
    docs: list[dict[str, Any]],
    *,
    n_train: int,
    n_selection: int,
    n_lockbox: int,
    seed: int = 1234,
    min_long_fraction: float = 0.25,
    long_token_threshold: int = 2051,
) -> dict[str, list[dict[str, Any]]]:
    """Deterministically deduplicate and partition ``docs`` into disjoint train/selection/lockbox.

    Global SHA-256 deduplication runs *before* any assignment so duplicate texts across
    sources can never leak between splits. Each non-empty split is guaranteed to contain
    at least ``ceil(min_long_fraction * n_split)`` sequences with
    ``len(input_ids) > long_token_threshold``.
    """
    for name, count in (
        ("n_train", n_train),
        ("n_selection", n_selection),
        ("n_lockbox", n_lockbox),
    ):
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"{name} must be an integer >= 0, got {count!r}")
    if isinstance(min_long_fraction, bool) or not math.isfinite(float(min_long_fraction)):
        raise ValueError(f"min_long_fraction must be finite in [0, 1], got {min_long_fraction!r}")
    min_lf = float(min_long_fraction)
    if min_lf < 0.0 or min_lf > 1.0:
        raise ValueError(f"min_long_fraction must be in [0, 1], got {min_long_fraction!r}")
    if (
        isinstance(long_token_threshold, bool)
        or not isinstance(long_token_threshold, int)
        or long_token_threshold < 0
    ):
        raise ValueError(
            f"long_token_threshold must be an integer >= 0, got {long_token_threshold!r}"
        )

    # 1. Global deduplication BEFORE splitting.
    seen_hashes: set[str] = set()
    unique_docs: list[dict[str, Any]] = []
    for idx, raw_doc in enumerate(docs):
        if not isinstance(raw_doc, dict):
            raise ValueError(f"docs[{idx}] must be a dict, got {type(raw_doc).__name__}")
        h = _doc_hash(raw_doc)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        ids = _validate_input_ids(raw_doc.get("input_ids"), idx)
        copy_doc = dict(raw_doc)
        copy_doc["input_ids"] = ids
        copy_doc["sha256"] = h
        copy_doc["domain"] = str(raw_doc.get("domain", "default"))
        copy_doc["n_tokens"] = len(ids)
        copy_doc["is_long"] = len(ids) > long_token_threshold
        unique_docs.append(copy_doc)

    targets = {"lockbox": n_lockbox, "selection": n_selection, "train": n_train}
    total_needed = n_train + n_selection + n_lockbox
    if len(unique_docs) < total_needed:
        raise ValueError(
            f"insufficient unique documents after deduplication: got {len(unique_docs)}, "
            f"need {total_needed} (train={n_train}, selection={n_selection}, lockbox={n_lockbox})"
        )

    long_pool = _round_robin_by_domain([d for d in unique_docs if d["is_long"]], seed=seed)
    short_pool = _round_robin_by_domain([d for d in unique_docs if not d["is_long"]], seed=seed)

    req_long: dict[str, int] = {
        split: (math.ceil(min_lf * count - 1e-12) if count > 0 and min_lf > 0.0 else 0)
        for split, count in targets.items()
    }
    total_req_long = sum(req_long.values())
    if len(long_pool) < total_req_long:
        raise ValueError(
            f"insufficient long sequences (> {long_token_threshold} tokens) for "
            f"min_long_fraction={min_lf:.4f}: got {len(long_pool)}, need >= {total_req_long}"
        )

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "selection": [], "lockbox": []}
    split_order = ("lockbox", "selection", "train")

    # 2. Allocate required long documents round-robin across splits for domain balance.
    long_idx = 0
    while any(len(splits[s]) < req_long[s] for s in split_order):
        for s in split_order:
            if len(splits[s]) < req_long[s]:
                splits[s].append(long_pool[long_idx])
                long_idx += 1

    # 3. Fill remaining slots from short_pool first, then any leftover long_pool docs.
    remaining_short = short_pool
    remaining_long = long_pool[long_idx:]
    fill_pool = remaining_short + remaining_long
    fill_idx = 0
    while any(len(splits[s]) < targets[s] for s in split_order):
        for s in split_order:
            if len(splits[s]) < targets[s]:
                splits[s].append(fill_pool[fill_idx])
                fill_idx += 1

    # 4. Strict verification of sizes, long fraction, and pairwise disjointness.
    hash_sets: dict[str, set[str]] = {}
    for s in ("train", "selection", "lockbox"):
        expected = targets[s]
        actual = len(splits[s])
        if actual != expected:
            raise ValueError(f"split {s!r} size mismatch: expected {expected}, got {actual}")
        if actual > 0 and min_lf > 0.0:
            n_long_s = sum(1 for d in splits[s] if d["is_long"])
            frac_s = float(n_long_s) / float(actual)
            if frac_s < min_lf - 1e-12:
                raise ValueError(
                    f"split {s!r} long fraction {n_long_s}/{actual} = {frac_s:.4f} "
                    f"below required {min_lf:.4f} (> {long_token_threshold} tokens)"
                )
        hash_sets[s] = {str(d["sha256"]) for d in splits[s]}

    pairs = (("train", "selection"), ("train", "lockbox"), ("selection", "lockbox"))
    for a, b in pairs:
        overlap = hash_sets[a] & hash_sets[b]
        if overlap:
            raise ValueError(
                f"cross-split leakage detected between {a!r} and {b!r}: {len(overlap)}"
            )

    return splits


def load_local_corpus(path: str | Path, *, domain: str = "local") -> list[dict[str, Any]]:
    """Load documents from a local ``.jsonl``, ``.json``, ``.txt`` file or directory."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"local corpus path not found: {p}")

    files: list[Path]
    if p.is_dir():
        files = sorted(
            f
            for f in p.rglob("*")
            if f.is_file() and f.suffix.lower() in (".jsonl", ".json", ".txt")
        )
    else:
        files = [p]

    docs: list[dict[str, Any]] = []
    for fpath in files:
        suf = fpath.suffix.lower()
        if suf == ".jsonl":
            for lineno, line in enumerate(fpath.read_text(encoding="utf-8").splitlines(), start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    item = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{fpath}:{lineno}: invalid JSONL line: {exc}") from exc
                if not isinstance(item, dict):
                    raise ValueError(f"{fpath}:{lineno}: JSONL record must be an object")
                rec = dict(item)
                rec.setdefault("domain", domain)
                rec.setdefault("source", str(fpath))
                docs.append(rec)
        elif suf == ".json":
            try:
                payload = json.loads(fpath.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{fpath}: invalid JSON: {exc}") from exc
            if isinstance(payload, dict):
                records = payload.get("docs") or payload.get("records")
                if not isinstance(records, list):
                    raise ValueError(f"{fpath}: JSON object must contain 'docs' or 'records' list")
            elif isinstance(payload, list):
                records = payload
            else:
                raise ValueError(f"{fpath}: JSON root must be a list or object")
            for idx, item in enumerate(records):
                if not isinstance(item, dict):
                    raise ValueError(f"{fpath}[{idx}]: record must be an object")
                rec = dict(item)
                rec.setdefault("domain", domain)
                rec.setdefault("source", str(fpath))
                docs.append(rec)
        elif suf == ".txt":
            content = fpath.read_text(encoding="utf-8")
            if content.strip():
                docs.append({"text": content, "domain": domain, "source": str(fpath)})
        else:
            raise ValueError(f"unsupported local corpus file type: {fpath}")
    return docs


def load_public_sources(sources: list[str], *, max_per_source: int = 2000) -> list[dict[str, Any]]:
    """Lazy-load public calibration corpora via Hugging Face ``datasets``."""
    if not sources:
        return []
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "public HF sources require the 'datasets' package; install datasets or pass --local-corpus"
        ) from exc

    docs: list[dict[str, Any]] = []
    for raw_spec in sources:
        spec = raw_spec.strip()
        if not spec:
            continue
        low = spec.lower()
        if low in _PUBLIC_SOURCE_SPECS:
            repo_id, cfg_name, split_name, text_mode = _PUBLIC_SOURCE_SPECS[low]
            domain = low
        elif spec.startswith("hf:"):
            parts = spec[3:].split(":")
            repo_id = parts[0]
            cfg_name = parts[1] if len(parts) > 1 and parts[1] else None
            split_name = parts[2] if len(parts) > 2 and parts[2] else "train"
            text_mode = "text"
            domain = repo_id
        else:
            raise ValueError(
                f"unknown public source {spec!r}; expected one of "
                f"{sorted(_PUBLIC_SOURCE_SPECS)} or 'hf:<repo>[:<config>[:<split>]]'"
            )

        ds = (
            load_dataset(repo_id, cfg_name, split=split_name)  # nosec B615
            if cfg_name
            else load_dataset(repo_id, split=split_name)  # nosec B615
        )
        taken = 0
        for row in ds:
            if taken >= max_per_source:
                break
            if not isinstance(row, dict):
                continue
            if text_mode == "question_answer":
                q = str(row.get("question", "")).strip()
                a = str(row.get("answer", "")).strip()
                text = f"{q}\n{a}".strip()
            else:
                text = str(row.get("text", "") or row.get("content", "")).strip()
            if not text:
                continue
            docs.append({"text": text, "domain": domain, "source": repo_id})
            taken += 1
    return docs


def _tokenize_missing_docs(
    docs: list[dict[str, Any]],
    *,
    tokenizer=None,
    tokenizer_name_or_path: str | None = None,
    trust_remote_code: bool = False,
) -> list[dict[str, Any]]:
    needs_tok = any("input_ids" not in d or d["input_ids"] is None for d in docs)
    if not needs_tok:
        return [dict(d) for d in docs]

    tok = tokenizer
    if tok is None:
        if not tokenizer_name_or_path:
            raise ValueError(
                "documents without 'input_ids' require a tokenizer callable or --tokenizer"
            )
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "tokenizing raw text via --tokenizer requires the 'transformers' package"
            ) from exc
        tok = AutoTokenizer.from_pretrained(  # nosec B615
            tokenizer_name_or_path, trust_remote_code=bool(trust_remote_code)
        )

    out: list[dict[str, Any]] = []
    for idx, d in enumerate(docs):
        rec = dict(d)
        if rec.get("input_ids") is None:
            text = rec.get("text")
            if text is None or not str(text):
                raise ValueError(f"docs[{idx}] lacks both 'input_ids' and non-empty 'text'")
            if callable(tok):
                encoded = tok(str(text))
                if isinstance(encoded, dict) and "input_ids" in encoded:
                    rec["input_ids"] = list(encoded["input_ids"])
                elif isinstance(encoded, (list, tuple)):
                    rec["input_ids"] = list(encoded)
                else:
                    raise ValueError(
                        f"tokenizer callable returned unexpected type {type(encoded).__name__}"
                    )
            elif hasattr(tok, "encode"):
                rec["input_ids"] = list(tok.encode(str(text)))
            else:
                raise ValueError("tokenizer must be callable or provide .encode(text)")
        out.append(rec)
    return out


def _split_stats(split_docs: list[dict[str, Any]]) -> dict[str, Any]:
    domains: dict[str, int] = {}
    total_tokens = 0
    long_count = 0
    for d in split_docs:
        dom = str(d.get("domain", "default"))
        domains[dom] = domains.get(dom, 0) + 1
        total_tokens += int(d["n_tokens"])
        if d["is_long"]:
            long_count += 1
    count = len(split_docs)
    return {
        "count": count,
        "total_tokens": total_tokens,
        "long_count": long_count,
        "long_fraction": round(float(long_count) / float(count), 6) if count > 0 else 0.0,
        "domain_counts": dict(sorted(domains.items())),
    }


def _pack_short_docs_for_long_budget(
    docs: list[dict[str, Any]],
    *,
    min_long_fraction: float,
    long_token_threshold: int,
    n_needed_docs: int,
    max_packed_tokens: int = 4096,
) -> list[dict[str, Any]]:
    """Pack consecutive short documents from the same domain when public sources lack long docs."""
    if min_long_fraction <= 0.0 or not docs:
        return docs
    long_docs = [d for d in docs if len(d["input_ids"]) >= long_token_threshold]
    short_docs = [d for d in docs if len(d["input_ids"]) < long_token_threshold]
    target_long = max(1, math.ceil(float(n_needed_docs) * float(min_long_fraction)))
    if len(long_docs) >= target_long or not short_docs:
        return docs

    by_dom: dict[str, list[dict[str, Any]]] = {}
    for d in short_docs:
        by_dom.setdefault(str(d.get("domain", "default")), []).append(d)

    packed_long: list[dict[str, Any]] = []
    remaining_short: list[dict[str, Any]] = []
    target_pack_len = min(max(long_token_threshold + 128, long_token_threshold), max_packed_tokens)
    dom_order = sorted(by_dom)
    still_needed = target_long - len(long_docs)

    for dom in dom_order:
        items = by_dom[dom]
        buf_ids: list[int] = []
        buf_sources: list[str] = []
        buf_idx = 0
        for d in items:
            if len(packed_long) >= still_needed and not buf_ids:
                remaining_short.append(d)
                continue
            ids = list(d["input_ids"])
            if buf_ids and len(buf_ids) + len(ids) > max_packed_tokens:
                if len(buf_ids) >= long_token_threshold:
                    packed_long.append(
                        {
                            "input_ids": buf_ids,
                            "domain": dom,
                            "source": buf_sources[0] if buf_sources else dom,
                            "doc_id": f"packed:{dom}:{buf_idx}",
                        }
                    )
                    buf_idx += 1
                    buf_ids = []
                    buf_sources = []
                    if len(packed_long) >= still_needed:
                        remaining_short.append(d)
                        continue
            buf_ids.extend(ids)
            buf_sources.append(str(d.get("source", dom)))
            if len(buf_ids) >= target_pack_len:
                packed_long.append(
                    {
                        "input_ids": buf_ids[:max_packed_tokens],
                        "domain": dom,
                        "source": buf_sources[0] if buf_sources else dom,
                        "doc_id": f"packed:{dom}:{buf_idx}",
                    }
                )
                buf_idx += 1
                buf_ids = []
                buf_sources = []
        if buf_ids:
            if len(buf_ids) >= long_token_threshold:
                packed_long.append(
                    {
                        "input_ids": buf_ids[:max_packed_tokens],
                        "domain": dom,
                        "source": buf_sources[0] if buf_sources else dom,
                        "doc_id": f"packed:{dom}:{buf_idx}",
                    }
                )
            else:
                remaining_short.append(
                    {
                        "input_ids": buf_ids,
                        "domain": dom,
                        "source": buf_sources[0] if buf_sources else dom,
                    }
                )

    return long_docs + packed_long + remaining_short


def build_calib_splits(
    out_dir: str | Path,
    *,
    docs: list[dict[str, Any]] | None = None,
    local_corpora: list[str | Path] | None = None,
    sources: list[str] | None = None,
    tokenizer=None,
    tokenizer_name_or_path: str | None = None,
    trust_remote_code: bool = False,
    n_train: int = 128,
    n_selection: int = 64,
    n_lockbox: int = 64,
    seed: int = 1234,
    min_long_fraction: float = 0.25,
    long_token_threshold: int = 2051,
    max_per_source: int = 2000,
    write_cal_data: bool = False,
    cal_min_2k_rows: int = 64,
    cal_col_2k: int = 2048,
    cal_col_4k: int = 4096,
    pad_token_id: int = 0,
    output_format: str = "pt",
) -> dict[str, Any]:
    """Build deterministic disjoint train/selection/lockbox splits and write ``manifest.json``."""
    if output_format not in ("pt", "json"):
        raise ValueError(f"output_format must be 'pt' or 'json', got {output_format!r}")

    gathered: list[dict[str, Any]] = []
    if docs is not None:
        gathered.extend(docs)
    for lp in local_corpora or []:
        gathered.extend(load_local_corpus(lp))
    if sources:
        gathered.extend(load_public_sources(sources, max_per_source=max_per_source))
    if not gathered:
        raise ValueError("no calibration documents provided")

    n_input_docs = len(gathered)
    tokenized = _tokenize_missing_docs(
        gathered,
        tokenizer=tokenizer,
        tokenizer_name_or_path=tokenizer_name_or_path,
        trust_remote_code=trust_remote_code,
    )
    if sources and not docs and not local_corpora:
        tokenized = _pack_short_docs_for_long_budget(
            tokenized,
            min_long_fraction=min_long_fraction,
            long_token_threshold=long_token_threshold,
            n_needed_docs=int(n_train) + int(n_selection) + int(n_lockbox),
            max_packed_tokens=max(int(cal_col_4k), int(long_token_threshold) + 256),
        )
    # Count unique hashes before splitting so manifest records exact deduplication stats.
    n_unique_docs = len({_doc_hash(d) for d in tokenized})
    splits = assign_disjoint_splits(
        tokenized,
        n_train=n_train,
        n_selection=n_selection,
        n_lockbox=n_lockbox,
        seed=seed,
        min_long_fraction=min_long_fraction,
        long_token_threshold=long_token_threshold,
    )

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    ext = "pt" if output_format == "pt" else "json"
    files_manifest: dict[str, dict[str, Any]] = {}
    for split_name in ("train", "selection", "lockbox"):
        fpath = out_root / f"{split_name}.{ext}"
        if output_format == "pt":
            atomic_torch_save(splits[split_name], fpath)
        else:
            atomic_write_text(fpath, json.dumps(splits[split_name], indent=1) + "\n")
        files_manifest[fpath.name] = {
            "path": str(fpath),
            "sha256": _file_sha256(fpath),
            "bytes": int(fpath.stat().st_size),
        }

    cal_summary: dict[str, Any] | None = None
    if write_cal_data:
        docs_2k: list[list[int]] = []
        docs_4k: list[list[int]] = []
        for idx, d in enumerate(splits["train"]):
            ids = d["input_ids"]
            if len(ids) > int(cal_col_4k):
                raise ValueError(
                    f"train[{idx}] length {len(ids)} exceeds cal_col_4k={cal_col_4k}; "
                    "refusing silent truncation"
                )
            if len(ids) <= int(cal_col_2k):
                docs_2k.append(ids)
            else:
                docs_4k.append(ids)
        cal_path = out_root / "cal_data.safetensors"
        cal_summary = calibrate.build_multilength_cal_data(
            docs_2k,
            docs_4k,
            cal_path,
            min_2k_rows=cal_min_2k_rows,
            min_4k_fraction=min_long_fraction,
            col_2k=cal_col_2k,
            col_4k=cal_col_4k,
            pad_token_id=pad_token_id,
        )
        files_manifest[cal_path.name] = {
            "path": str(cal_path),
            "sha256": _file_sha256(cal_path),
            "bytes": int(cal_path.stat().st_size),
        }

    manifest: dict[str, Any] = {
        "schema": "calib_splits_v1",
        "seed": int(seed),
        "min_long_fraction": float(min_long_fraction),
        "long_token_threshold": int(long_token_threshold),
        "output_format": output_format,
        "n_input_docs": n_input_docs,
        "n_unique_docs": n_unique_docs,
        "n_duplicates_removed": n_input_docs - n_unique_docs,
        "zero_overlap_verified": True,
        "splits": {name: _split_stats(splits[name]) for name in ("train", "selection", "lockbox")},
        "files": files_manifest,
        "cal_data": cal_summary,
    }
    manifest_path = out_root / "manifest.json"
    atomic_write_text(manifest_path, json.dumps(manifest, indent=2) + "\n")
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ``hybrid-ptq build-calib``."""
    ap = argparse.ArgumentParser(
        description="Build deterministic disjoint train/selection/lockbox calibration splits."
    )
    ap.add_argument("--out-dir", required=True, help="output directory for splits + manifest.json")
    ap.add_argument(
        "--local-corpus",
        action="append",
        default=[],
        help="local .jsonl/.json/.txt file or directory (repeatable)",
    )
    ap.add_argument(
        "--sources",
        default="",
        help="comma-separated public sources (e.g. wikitext,gsm8k or hf:<repo>[:<cfg>[:<split>]])",
    )
    ap.add_argument("--tokenizer", default=None, help="HF tokenizer name or local directory")
    ap.add_argument(
        "--trust-remote-code",
        action="store_true",
        default=False,
        help="allow executing custom tokenizer code (audit repo first)",
    )
    ap.add_argument("--n-train", type=int, default=128)
    ap.add_argument("--n-selection", type=int, default=64)
    ap.add_argument("--n-lockbox", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--min-long-fraction", type=float, default=0.25)
    ap.add_argument("--long-token-threshold", type=int, default=2051)
    ap.add_argument("--max-per-source", type=int, default=2000)
    ap.add_argument(
        "--write-cal-data",
        action="store_true",
        default=False,
        help="also pack train split into cal_data.safetensors",
    )
    ap.add_argument("--cal-min-2k-rows", type=int, default=64)
    ap.add_argument("--cal-col-2k", type=int, default=2048)
    ap.add_argument("--cal-col-4k", type=int, default=4096)
    ap.add_argument("--pad-token-id", type=int, default=0)
    ap.add_argument("--format", dest="output_format", choices=("pt", "json"), default="pt")
    args = ap.parse_args(argv)

    source_list = [s.strip() for s in args.sources.split(",") if s.strip()]
    manifest = build_calib_splits(
        args.out_dir,
        local_corpora=args.local_corpus,
        sources=source_list,
        tokenizer_name_or_path=args.tokenizer,
        trust_remote_code=bool(args.trust_remote_code),
        n_train=args.n_train,
        n_selection=args.n_selection,
        n_lockbox=args.n_lockbox,
        seed=args.seed,
        min_long_fraction=args.min_long_fraction,
        long_token_threshold=args.long_token_threshold,
        max_per_source=args.max_per_source,
        write_cal_data=bool(args.write_cal_data),
        cal_min_2k_rows=args.cal_min_2k_rows,
        cal_col_2k=args.cal_col_2k,
        cal_col_4k=args.cal_col_4k,
        pad_token_id=args.pad_token_id,
        output_format=args.output_format,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
