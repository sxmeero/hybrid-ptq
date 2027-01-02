"""Header-only CPU preflight inspector for Hugging Face / EXL3 checkpoints.

Runs 100% on CPU with ZERO ``torch``, ``safetensors``, ``transformers``, or ``exllamav3``
imports required (uses a strict pure-stdlib safetensors binary header reader).
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import math
import re
import struct
from pathlib import Path
from typing import Any

from ..adapters import get_adapter
from ..adapters.base import ModelSpec, TensorInfo
from .atomic_io import atomic_write_text
from .convert_exl3 import parse_semver
from .vram_compiler import predict_peak_vram_gib

MAX_SAFETENSORS_HEADER_BYTES = 256 * 1024 * 1024
EXL3_SECURITY_CVES = (
    "CVE-2026-84286",
    "CVE-2026-124994",
    "CVE-2026-124996",
)
_EXL3_PART_SUFFIXES = (".trellis", ".suh", ".svh", ".mcg", ".mul1", ".scale", ".scales")
_HF_LINEAR_SUFFIXES = (".weight", ".bias")
_VISION_PREFIXES = (
    "visual.",
    "model.visual.",
    "vision_model.",
    "model.vision_model.",
    "mlp1.",
    "model.mlp1.",
    "vision_projector.",
    "model.vision_projector.",
    "multi_modal_projector.",
    "model.multi_modal_projector.",
)
_RESERVED_TOKEN_RE = re.compile(
    r"^(?:<\|(?:reserved(?:_special)?_token|reserved|extra|unused)[^|]*\|>|<reserved_\d+>)$",
    re.IGNORECASE,
)
_EXCLUDED_QUANT_ROLES = frozenset(
    {
        "vision",
        "mtp",
        "embed",
        "vocab_out",
        "ngram_sidecar",
        "norm",
        "fp32_guard",
        "fp16_guard",
        "moe_router",
        "hyper_connection",
        "gdn_guard",
    }
)
_STACKED_EXPERT_KIND_RE = re.compile(r"\.experts\.(?P<kind>gate_up_proj|down_proj)(?:\.weight)?$")


def _read_single_safetensors_header(
    shard_path: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Read one safetensors file header using pure stdlib ``struct`` + ``json``."""
    file_size = shard_path.stat().st_size
    if file_size < 8:
        raise ValueError(f"{shard_path.name}: file too small ({file_size} bytes) for safetensors")
    with open(shard_path, "rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"{shard_path.name}: truncated 8-byte header length prefix")
        (header_len,) = struct.unpack("<Q", raw_len)
        if header_len <= 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError(
                f"{shard_path.name}: invalid safetensors header length {header_len} "
                f"(allowed 1..{MAX_SAFETENSORS_HEADER_BYTES})"
            )
        if 8 + header_len > file_size:
            raise ValueError(
                f"{shard_path.name}: header length {header_len} exceeds file size {file_size}"
            )
        raw_header = f.read(header_len)
        if len(raw_header) != header_len:
            raise ValueError(
                f"{shard_path.name}: truncated header (read {len(raw_header)}/{header_len} bytes)"
            )
    try:
        parsed = json.loads(raw_header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{shard_path.name}: corrupt safetensors JSON header: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{shard_path.name}: safetensors header must be a JSON object")

    metadata: dict[str, str] = {}
    raw_meta = parsed.get("__metadata__")
    if isinstance(raw_meta, dict):
        metadata = {str(k): str(v) for k, v in raw_meta.items()}

    tensors: dict[str, dict[str, Any]] = {}
    for name, entry in parsed.items():
        if name == "__metadata__":
            continue
        if not isinstance(entry, dict):
            raise ValueError(f"{shard_path.name}: header entry for {name!r} must be a dict")
        dtype = entry.get("dtype")
        raw_shape = entry.get("shape")
        if not isinstance(dtype, str) or not dtype:
            raise ValueError(f"{shard_path.name}: tensor {name!r} missing valid dtype")
        if not isinstance(raw_shape, list):
            raise ValueError(f"{shard_path.name}: tensor {name!r} missing shape list")
        shape_list: list[int] = []
        for dim in raw_shape:
            if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
                raise ValueError(
                    f"{shard_path.name}: tensor {name!r} has invalid dimension {dim!r}"
                )
            shape_list.append(dim)
        tensors[str(name)] = {
            "dtype": dtype,
            "shape": tuple(shape_list),
            "shard": shard_path.name,
        }
    return tensors, metadata


def read_safetensors_headers_stdlib(
    model_dir: str | Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, str]]]:
    """Read all safetensors headers in ``model_dir`` without ``torch`` or ``safetensors``.

    Supports both ``model.safetensors.index.json`` (enforcing shard containment inside
    ``model_dir`` and shard existence) and unindexed ``*.safetensors`` files.
    Rejects absurd header lengths and conflicting duplicate tensor shapes/dtypes across shards.
    """
    root = Path(model_dir)
    root_resolved = root.resolve()
    index_path = root / "model.safetensors.index.json"

    if index_path.is_file():
        try:
            idx_data = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"corrupt safetensors index JSON {index_path}: {exc}") from exc
        wmap = idx_data.get("weight_map") if isinstance(idx_data, dict) else None
        if not isinstance(wmap, dict) or not wmap:
            raise ValueError(f"invalid or empty weight_map in {index_path}")
        shard_names = sorted({str(v) for v in wmap.values()})
        files: list[Path] = []
        for sname in shard_names:
            sp_rel = Path(sname)
            if not sname or sp_rel.is_absolute() or ".." in sp_rel.parts or "\\" in sname:
                raise ValueError(f"safetensors index shard path escapes model_dir: {sname!r}")
            candidate = root / sp_rel
            if not candidate.parent.resolve().is_relative_to(root_resolved):
                raise ValueError(f"safetensors index shard path escapes model_dir: {sname!r}")
            if not candidate.is_file():
                raise FileNotFoundError(f"indexed safetensors shard missing: {candidate}")
            files.append(candidate)
    else:
        files = sorted(root.glob("*.safetensors"))

    all_tensors: dict[str, dict[str, Any]] = {}
    all_metadata: dict[str, dict[str, str]] = {}
    for shard_path in files:
        tensors, meta = _read_single_safetensors_header(shard_path)
        all_metadata[shard_path.name] = meta
        for name, info in tensors.items():
            prev = all_tensors.get(name)
            if prev is not None and (
                prev["dtype"] != info["dtype"] or prev["shape"] != info["shape"]
            ):
                raise ValueError(
                    f"conflicting duplicate tensor {name!r} across shards "
                    f"{prev['shard']} ({prev['dtype']} {prev['shape']}) vs "
                    f"{info['shard']} ({info['dtype']} {info['shape']})"
                )
            all_tensors[name] = info
    return all_tensors, all_metadata


def _is_positive_int(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, int) and val > 0


def _is_vision_tensor_key(key: str) -> bool:
    return key.startswith(_VISION_PREFIXES)


def _strip_exl3_or_hf_suffix(key: str) -> tuple[str, str]:
    for suf in _EXL3_PART_SUFFIXES:
        if key.endswith(suf):
            return key[: -len(suf)], suf
    for suf in _HF_LINEAR_SUFFIXES:
        if key.endswith(suf):
            return key[: -len(suf)], suf
    return key, ""


def _effective_text_config(config: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    if isinstance(config.get("text_config"), dict):
        return "text_config", config["text_config"]
    if isinstance(config.get("llm_config"), dict):
        return "llm_config", config["llm_config"]
    return "top_level", config


def _detect_exllamav3_version() -> str | None:
    """Detect installed ``exllamav3`` version without importing it when absent."""
    try:
        return importlib.metadata.version("exllamav3")
    except importlib.metadata.PackageNotFoundError:
        pass
    if importlib.util.find_spec("exllamav3") is None:
        return None
    try:
        from .export_stock import get_exllamav3_version

        return get_exllamav3_version()
    except (ImportError, OSError, RuntimeError, ValueError):
        return None


def _is_excluded_without_adapter(key: str) -> bool:
    low = key.lower()
    if _is_vision_tensor_key(key) or key.startswith("mtp.") or ".mtp." in key:
        return True
    if "embed_tokens" in key or key == "lm_head" or key.startswith("lm_head."):
        return True
    if ".ngram_embedding" in key:
        return True
    if "norm" in low or low.endswith(("a_log", "dt_bias")):
        return True
    if key.endswith((".mlp.gate", ".mlp.shared_expert_gate")):
        return True
    return False


def _extract_auto_map_local_modules(obj: Any) -> list[tuple[str, str]]:
    """Return ``(key, module_filename)`` pairs for local ``auto_map`` entries."""
    out: list[tuple[str, str]] = []
    if not isinstance(obj, dict):
        return out
    for k, val in obj.items():
        items = val if isinstance(val, list) else [val]
        for entry in items:
            if not isinstance(entry, str) or not entry.strip():
                continue
            ref = entry.strip()
            if "--" in ref:
                # External Hub repo reference (e.g. "org/repo--modeling_foo.FooModel").
                continue
            mod_name = ref.split(".", 1)[0].strip()
            if mod_name:
                out.append((str(k), f"{mod_name}.py"))
    return out


def _inspect_vocab_and_tokenizer(
    model_dir: Path,
    eff_cfg: dict[str, Any],
    headers: dict[str, dict[str, Any]],
) -> tuple[bool, dict[str, Any]]:
    raw_v_pad = eff_cfg.get("vocab_size")
    v_pad = int(raw_v_pad) if _is_positive_int(raw_v_pad) else None

    head_rows: int | None = None
    embed_rows: int | None = None
    for k, info in headers.items():
        shp = info["shape"]
        if (
            k in ("lm_head.weight", "model.language_model.lm_head.weight")
            or k.endswith(".lm_head.weight")
        ) and len(shp) == 2:
            head_rows = int(shp[0])
        elif k.endswith("lm_head.svh") and len(shp) == 1:
            head_rows = int(shp[0])
        if ("embed_tokens.weight" in k or k.endswith("embed_tokens")) and len(shp) == 2:
            embed_rows = int(shp[0])

    non_reserved_ids: set[int] = set()
    reserved_ids: set[int] = set()
    reserved_samples: list[dict[str, Any]] = []
    tokenizer_sources: list[str] = []
    tok_parse_errors: list[str] = []

    tok_json_path = model_dir / "tokenizer.json"
    if tok_json_path.is_file():
        tokenizer_sources.append("tokenizer.json")
        try:
            tok_data = json.loads(tok_json_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            tok_parse_errors.append(f"tokenizer.json: {exc}")
            tok_data = {}
        if isinstance(tok_data, dict):
            model_sec = tok_data.get("model")
            vocab_map = model_sec.get("vocab") if isinstance(model_sec, dict) else None
            if isinstance(vocab_map, dict):
                for tok_str, tok_id in vocab_map.items():
                    if isinstance(tok_id, bool) or not isinstance(tok_id, int) or tok_id < 0:
                        continue
                    if _RESERVED_TOKEN_RE.match(str(tok_str)):
                        reserved_ids.add(tok_id)
                        if len(reserved_samples) < 10:
                            reserved_samples.append({"id": tok_id, "token": str(tok_str)})
                    else:
                        non_reserved_ids.add(tok_id)
            added = tok_data.get("added_tokens")
            if isinstance(added, list):
                for entry in added:
                    if not isinstance(entry, dict):
                        continue
                    tok_id = entry.get("id")
                    tok_str = str(entry.get("content", ""))
                    if isinstance(tok_id, bool) or not isinstance(tok_id, int) or tok_id < 0:
                        continue
                    if _RESERVED_TOKEN_RE.match(tok_str):
                        reserved_ids.add(tok_id)
                        if len(reserved_samples) < 10:
                            reserved_samples.append({"id": tok_id, "token": tok_str})
                    else:
                        non_reserved_ids.add(tok_id)

    tok_cfg_path = model_dir / "tokenizer_config.json"
    if tok_cfg_path.is_file():
        tokenizer_sources.append("tokenizer_config.json")
        try:
            tcfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            tok_parse_errors.append(f"tokenizer_config.json: {exc}")
            tcfg = {}
        if isinstance(tcfg, dict):
            decoder = tcfg.get("added_tokens_decoder")
            if isinstance(decoder, dict):
                for str_id, entry in decoder.items():
                    try:
                        tok_id = int(str_id)
                    except ValueError:
                        continue
                    if tok_id < 0 or not isinstance(entry, dict):
                        continue
                    tok_str = str(entry.get("content", ""))
                    if _RESERVED_TOKEN_RE.match(tok_str):
                        reserved_ids.add(tok_id)
                        if len(reserved_samples) < 10:
                            reserved_samples.append({"id": tok_id, "token": tok_str})
                    else:
                        non_reserved_ids.add(tok_id)

    v_tok: int | None = None
    for cfg_key in ("valid_vocab_size", "tokenizer_vocab_size"):
        if _is_positive_int(eff_cfg.get(cfg_key)):
            v_tok = int(eff_cfg[cfg_key])
            break

    reserved_tail_start: int | None = None
    if reserved_ids:
        max_non_res = max(non_reserved_ids) if non_reserved_ids else -1
        tail_candidates = [rid for rid in reserved_ids if rid > max_non_res]
        if tail_candidates:
            reserved_tail_start = min(tail_candidates)

    if v_tok is None:
        if non_reserved_ids and reserved_tail_start is not None:
            # Prefer contiguous tail boundary when reserved tokens follow the vocab densely.
            max_non_res = max(non_reserved_ids)
            if reserved_tail_start == max_non_res + 1:
                v_tok = reserved_tail_start
            else:
                v_tok = reserved_tail_start
        elif non_reserved_ids:
            v_tok = max(non_reserved_ids) + 1
        elif reserved_tail_start is not None:
            v_tok = reserved_tail_start

    errors: list[str] = list(tok_parse_errors)
    if v_pad is None:
        errors.append("missing or invalid vocab_size in effective text config")
    if head_rows is not None and v_pad is not None and head_rows != v_pad:
        errors.append(f"lm_head row count {head_rows} != config vocab_size {v_pad}")
    if embed_rows is not None and v_pad is not None and embed_rows != v_pad:
        errors.append(f"embed_tokens row count {embed_rows} != config vocab_size {v_pad}")
    if v_tok is not None and v_pad is not None and v_tok > v_pad:
        errors.append(f"tokenizer V_tok {v_tok} > config vocab_size V_pad {v_pad}")

    padded_tail_count = (v_pad - v_tok) if (v_pad is not None and v_tok is not None) else None
    has_padded_tail = bool(padded_tail_count is not None and padded_tail_count > 0)

    detail = {
        "v_tok": v_tok,
        "v_pad": v_pad,
        "padded_tail_count": padded_tail_count,
        "has_padded_tail": has_padded_tail,
        "reserved_tail_start": reserved_tail_start,
        "reserved_tail_tokens": reserved_samples,
        "head_rows": head_rows,
        "embed_rows": embed_rows,
        "tokenizer_sources": tokenizer_sources,
        "errors": errors,
    }
    return len(errors) == 0, detail


def _build_fallback_spec(
    eff_cfg: dict[str, Any], config: dict[str, Any], headers: dict[str, dict[str, Any]]
) -> ModelSpec:
    n_layers = int(eff_cfg.get("num_hidden_layers") or 0)
    hidden = int(eff_cfg.get("hidden_size") or 0)
    vocab = int(eff_cfg.get("vocab_size") or 0)
    tensors: list[TensorInfo] = []
    for k, info in headers.items():
        if not k.endswith(".weight"):
            continue
        base = k[: -len(".weight")]
        shp = tuple(int(x) for x in info["shape"])
        if len(shp) != 2:
            continue
        is_embed = "embed_tokens" in base
        is_head = base == "lm_head" or base.endswith(".lm_head")
        is_vision = _is_vision_tensor_key(base)
        is_mtp = base.startswith("mtp.") or ".mtp." in base
        is_sidecar = ".ngram_embedding" in base
        role = "other"
        if is_head:
            role = "vocab_out"
        elif is_embed:
            role = "embed"
        elif is_vision:
            role = "vision"
        elif is_mtp:
            role = "mtp"
        elif is_sidecar:
            role = "ngram_sidecar"
        tensors.append(
            TensorInfo(
                name=base,
                shape=shp,
                layer=None,
                role=role,
                is_embed=is_embed,
                is_head=is_head,
                is_mtp=is_mtp,
                is_vision=is_vision,
                is_sidecar=is_sidecar,
            )
        )
    if vocab > 0 and not any(t.is_head for t in tensors) and hidden > 0:
        tensors.append(
            TensorInfo(
                name="lm_head",
                shape=(vocab, hidden),
                layer=None,
                role="vocab_out",
                is_head=True,
            )
        )
    return ModelSpec(
        family="generic",
        model_name=str(config.get("_name_or_path", "") or ""),
        n_layers=max(n_layers, 0),
        hidden_size=max(hidden, 0),
        tensors=tensors,
        config=config,
    )


def _estimate_resident_bytes(spec: ModelSpec, default_bpw: float = 2.5) -> int:
    trunk_params = sum(t.params for t in spec.trunk())
    head = spec.head()
    head_bytes = int(round(head.params * 6.0 / 8.0)) if head is not None else 0
    overhead_bytes = sum(
        (t.shape[0] + t.shape[1]) * 2 + 4 for t in spec.trunk() if len(t.shape) == 2
    )
    guard_bytes = sum(
        t.guard_storage_bytes()
        for t in spec.tensors
        if not (
            t.is_embed
            or t.is_head
            or t.is_mtp
            or t.is_vision
            or t.is_sidecar
            or t.is_quantizable_linear
        )
    )
    return int(round(trunk_params * default_bpw / 8.0)) + head_bytes + overhead_bytes + guard_bytes


def inspect_hf_dir(
    model_dir: str | Path,
    *,
    adapter_name: str | None = None,
    resident_budget_gb: float | None = None,
    kv_bits: int = 4,
    context_len: int = 8192,
    max_vram_gib: float | None = None,
    has_ple_disk: bool | None = None,
    min_exl3_version: tuple[int, int, int] = (1, 7, 6),
    recommended_exl3_version: tuple[int, int, int] = (1, 8, 0),
    require_exl3: bool = False,
    check_vision_parity: bool = True,
    expected_vision_keys: int | None = None,
) -> dict[str, Any]:
    """Run all 9 header-only CPU preflight checks on a HF or EXL3 checkpoint directory."""
    root = Path(model_dir)
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # 1. config_nesting
    # ------------------------------------------------------------------
    config: dict[str, Any] = {}
    eff_cfg: dict[str, Any] = {}
    nesting = "missing"
    adapter = None
    cfg_errors: list[str] = []
    cfg_path = root / "config.json"
    if not cfg_path.is_file():
        cfg_errors.append(f"missing config.json in {root}")
    else:
        try:
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            cfg_errors.append(f"invalid config.json: {exc}")
            loaded = None
        if isinstance(loaded, dict):
            config = loaded
            nesting, eff_cfg = _effective_text_config(config)
        elif loaded is not None:
            cfg_errors.append("config.json root must be a JSON object")

    core_missing = [
        k
        for k in ("hidden_size", "num_hidden_layers", "vocab_size")
        if not _is_positive_int(eff_cfg.get(k))
    ]
    if core_missing:
        cfg_errors.append(f"missing or invalid core text config fields: {core_missing}")

    if config:
        try:
            adapter = get_adapter(root, adapter_name)
        except KeyError as exc:
            if adapter_name is not None:
                cfg_errors.append(f"requested adapter {adapter_name!r} failed: {exc}")
            adapter = None
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            cfg_errors.append(f"adapter detection failed: {exc}")
            adapter = None

    mamba_ssm_dtype = eff_cfg.get("mamba_ssm_dtype", config.get("mamba_ssm_dtype"))
    mamba_ssm_cache_dtype = eff_cfg.get(
        "mamba_ssm_cache_dtype", config.get("mamba_ssm_cache_dtype")
    )
    mtp_cfg = config.get("mtp") if isinstance(config.get("mtp"), dict) else {}
    raw_mtp_layers = eff_cfg.get(
        "mtp_num_hidden_layers",
        config.get("mtp_num_hidden_layers", mtp_cfg.get("num_hidden_layers", 0)),
    )
    mtp_num_hidden_layers = int(raw_mtp_layers or 0) if not isinstance(raw_mtp_layers, bool) else 0

    ple_layer_ids = eff_cfg.get("ple_layer_ids", config.get("ple_layer_ids"))
    ple_layer_idx: int | None = None
    if ple_layer_ids is not None:
        if adapter is not None and hasattr(adapter, "ple_layer_idx"):
            try:
                ple_layer_idx = int(adapter.ple_layer_idx(config))
            except (ValueError, TypeError) as exc:
                cfg_errors.append(f"invalid ple_layer_ids: {exc}")
        elif isinstance(ple_layer_ids, list) and ple_layer_ids:
            try:
                idx = int(ple_layer_ids[0]) - 1
                if idx < 0:
                    cfg_errors.append(
                        f"ple_layer_ids must be 1-indexed >= 1, got {ple_layer_ids!r}"
                    )
                else:
                    ple_layer_idx = idx
            except (ValueError, TypeError) as exc:
                cfg_errors.append(f"invalid ple_layer_ids: {exc}")

    checks["config_nesting"] = len(cfg_errors) == 0
    details["config_nesting"] = {
        "nesting": nesting,
        "adapter": adapter.family if adapter is not None else None,
        "architectures": config.get("architectures"),
        "model_type": eff_cfg.get("model_type", config.get("model_type")),
        "hidden_size": eff_cfg.get("hidden_size"),
        "num_hidden_layers": eff_cfg.get("num_hidden_layers"),
        "vocab_size": eff_cfg.get("vocab_size"),
        "num_experts": eff_cfg.get("num_experts"),
        "mamba_ssm_dtype": mamba_ssm_dtype,
        "mamba_ssm_cache_dtype": mamba_ssm_cache_dtype,
        "mtp_num_hidden_layers": mtp_num_hidden_layers,
        "ple_layer_ids": ple_layer_ids,
        "ple_layer_idx": ple_layer_idx,
        "errors": cfg_errors,
    }

    # ------------------------------------------------------------------
    # Read safetensors headers once (pure stdlib)
    # ------------------------------------------------------------------
    headers: dict[str, dict[str, Any]] = {}
    shard_metadata: dict[str, dict[str, str]] = {}
    headers_ok = True
    header_error: str | None = None
    try:
        headers, shard_metadata = read_safetensors_headers_stdlib(root)
    except (OSError, ValueError, struct.error) as exc:
        headers_ok = False
        header_error = str(exc)

    details["headers"] = {
        "ok": headers_ok,
        "n_tensors": len(headers),
        "n_shards": len(shard_metadata),
        "error": header_error,
    }

    # ------------------------------------------------------------------
    # 2. linear_alignment & 3. stacked_expert_divisibility & 4. no_unknown_quantizable_roles
    # ------------------------------------------------------------------
    configured_experts = (
        int(eff_cfg["num_experts"]) if _is_positive_int(eff_cfg.get("num_experts")) else None
    )
    expert_violations: list[dict[str, Any]] = []
    expert_checked = 0
    expanded_shapes: dict[str, tuple[int, ...]] = {}
    expanded_expert_keys: dict[str, tuple[int, ...]] = {}
    raw_quantizable_2d: list[tuple[str, str, tuple[int, ...]]] = []

    for k, info in headers.items():
        if any(k.endswith(s) for s in _EXL3_PART_SUFFIXES):
            continue
        shp = tuple(int(x) for x in info["shape"])
        base = k[: -len(".weight")] if k.endswith(".weight") else k
        norm_base = adapter.normalize_key(base) if adapter is not None else base

        if len(shp) == 3:
            if _is_vision_tensor_key(norm_base) or ".ngram_embedding" in norm_base:
                continue
            m = _STACKED_EXPERT_KIND_RE.search(k)
            if m is not None:
                expert_checked += 1
                kind = m.group("kind")
                d0, d1, d2 = shp
                is_mtp = norm_base.startswith("mtp.") or ".mtp." in norm_base
                errs: list[str] = []
                if configured_experts is not None and not is_mtp and d0 != configured_experts:
                    errs.append(f"dim0={d0} != num_experts={configured_experts}")
                if kind == "gate_up_proj":
                    if d1 % 2 != 0:
                        errs.append(f"gate_up_proj dim1={d1} is not even")
                    elif (d1 // 2) % 16 != 0:
                        errs.append(f"gate_up_proj (dim1//2)={d1 // 2} not divisible by 16")
                    if d2 % 16 != 0:
                        errs.append(f"gate_up_proj dim2={d2} not divisible by 16")
                else:
                    if d1 % 16 != 0:
                        errs.append(f"down_proj dim1={d1} not divisible by 16")
                    if d2 % 16 != 0:
                        errs.append(f"down_proj dim2={d2} not divisible by 16")
                if errs:
                    expert_violations.append({"key": k, "shape": list(shp), "issues": errs})
                if adapter is not None and not errs:
                    try:
                        ex = adapter.expand_stacked_weight(norm_base, shp)
                    except ValueError as exc:
                        expert_violations.append(
                            {"key": k, "shape": list(shp), "issues": [str(exc)]}
                        )
                        ex = None
                    if ex:
                        expanded_shapes.update(ex)
                        if not is_mtp:
                            expanded_expert_keys.update(ex)
            continue

        if len(shp) == 2 and k.endswith(".weight"):
            raw_quantizable_2d.append((k, norm_base, shp))
            expanded_shapes[norm_base] = shp

    # 2. linear_alignment
    checked_linears = 0
    misaligned_16: list[dict[str, Any]] = []
    non_128_aligned: list[dict[str, Any]] = []

    trunk_2d_candidates: dict[str, tuple[int, ...]] = {}
    for _raw_k, norm_base, shp in raw_quantizable_2d:
        if adapter is not None:
            role = adapter.role_of(norm_base)
            if (
                role in _EXCLUDED_QUANT_ROLES
                or _is_vision_tensor_key(norm_base)
                or adapter.is_vision_key(norm_base)
                or adapter.is_mtp_key(norm_base)
                or adapter.is_embed_key(norm_base)
                or adapter.is_head_key(norm_base)
                or adapter.is_norm_key(norm_base)
                or adapter.is_fp32_guard_key(norm_base)
                or (hasattr(adapter, "is_sidecar_key") and adapter.is_sidecar_key(norm_base))
            ):
                continue
        elif _is_excluded_without_adapter(norm_base):
            continue
        trunk_2d_candidates[norm_base] = shp

    for exp_key, exp_shp in expanded_expert_keys.items():
        trunk_2d_candidates[exp_key] = exp_shp

    for name, shp in sorted(trunk_2d_candidates.items()):
        out_f, in_f = int(shp[0]), int(shp[1])
        checked_linears += 1
        if out_f % 16 != 0 or in_f % 16 != 0:
            misaligned_16.append({"key": name, "shape": [out_f, in_f]})
        if out_f % 128 != 0 or in_f % 128 != 0:
            non_128_aligned.append({"key": name, "shape": [out_f, in_f]})

    checks["linear_alignment"] = headers_ok and len(misaligned_16) == 0
    details["linear_alignment"] = {
        "checked_linears": checked_linears,
        "misaligned_16": misaligned_16,
        "non_128_count": len(non_128_aligned),
        "non_128_aligned": non_128_aligned[:50],
        "header_error": header_error,
    }

    # 3. stacked_expert_divisibility
    checks["stacked_expert_divisibility"] = headers_ok and len(expert_violations) == 0
    details["stacked_expert_divisibility"] = {
        "checked": expert_checked,
        "num_experts_config": configured_experts,
        "violations": expert_violations,
        "header_error": header_error,
    }

    # 4. no_unknown_quantizable_roles
    unknown_role_keys: list[str] = []
    checked_role_keys = 0
    role_counts: dict[str, int] = {}
    role_error: str | None = None
    if not headers_ok:
        role_error = header_error
    elif adapter is None and trunk_2d_candidates:
        role_error = "no_adapter_detected"
    elif adapter is not None:
        for _raw_k, norm_base, _shp in raw_quantizable_2d:
            if (
                _is_vision_tensor_key(norm_base)
                or adapter.is_vision_key(norm_base)
                or adapter.is_mtp_key(norm_base)
                or adapter.is_embed_key(norm_base)
                or adapter.is_head_key(norm_base)
                or adapter.is_norm_key(norm_base)
                or adapter.is_fp32_guard_key(norm_base)
                or (hasattr(adapter, "is_sidecar_key") and adapter.is_sidecar_key(norm_base))
            ):
                continue
            role = adapter.role_of(norm_base)
            if role in _EXCLUDED_QUANT_ROLES:
                continue
            checked_role_keys += 1
            role_counts[role] = role_counts.get(role, 0) + 1
            if role == "other":
                unknown_role_keys.append(norm_base)
        for exp_key in sorted(expanded_expert_keys):
            role = adapter.role_of(exp_key)
            checked_role_keys += 1
            role_counts[role] = role_counts.get(role, 0) + 1
            if role == "other":
                unknown_role_keys.append(exp_key)

    checks["no_unknown_quantizable_roles"] = (
        headers_ok and role_error is None and len(unknown_role_keys) == 0
    )
    details["no_unknown_quantizable_roles"] = {
        "checked": checked_role_keys,
        "role_counts": role_counts,
        "unknown_role_keys": sorted(unknown_role_keys),
        "error": role_error,
    }

    # ------------------------------------------------------------------
    # 5. vocab_padded_tail
    # ------------------------------------------------------------------
    vocab_ok, vocab_detail = _inspect_vocab_and_tokenizer(root, eff_cfg, headers)
    checks["vocab_padded_tail"] = vocab_ok
    details["vocab_padded_tail"] = vocab_detail

    # ------------------------------------------------------------------
    # 6. trust_remote_code_probe (static only; NEVER executes Python!)
    # ------------------------------------------------------------------
    local_python_files = sorted(p.name for p in root.glob("*.py")) if root.is_dir() else []
    auto_map_entries: dict[str, Any] = {}
    missing_local_files: list[str] = []
    trc_errors: list[str] = []
    if isinstance(config.get("auto_map"), dict):
        auto_map_entries["config.json"] = config["auto_map"]
        for _k, fname in _extract_auto_map_local_modules(config["auto_map"]):
            if not (root / fname).is_file():
                missing_local_files.append(fname)

    tokenizer_class: str | None = None
    tok_cfg_path = root / "tokenizer_config.json"
    tokenizer_config_ok = True
    if tok_cfg_path.is_file():
        try:
            tcfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            tokenizer_config_ok = False
            trc_errors.append(f"corrupt tokenizer_config.json: {exc}")
            tcfg = None
        if isinstance(tcfg, dict):
            tokenizer_class = (
                str(tcfg["tokenizer_class"]) if tcfg.get("tokenizer_class") is not None else None
            )
            if isinstance(tcfg.get("auto_map"), dict):
                auto_map_entries["tokenizer_config.json"] = tcfg["auto_map"]
                for _k, fname in _extract_auto_map_local_modules(tcfg["auto_map"]):
                    if not (root / fname).is_file():
                        missing_local_files.append(fname)

    missing_local_files = sorted(set(missing_local_files))
    requires_trc = bool(auto_map_entries or local_python_files)
    checks["trust_remote_code_probe"] = tokenizer_config_ok and len(missing_local_files) == 0
    details["trust_remote_code_probe"] = {
        "requires_trust_remote_code": requires_trc,
        "tokenizer_class": tokenizer_class,
        "auto_map_entries": auto_map_entries,
        "local_python_files": local_python_files,
        "missing_local_files": missing_local_files,
        "errors": trc_errors,
    }

    # ------------------------------------------------------------------
    # 7. exllamav3_security_floor
    # ------------------------------------------------------------------
    installed_ver = _detect_exllamav3_version()
    parsed_ver = parse_semver(installed_ver)
    min_str = ".".join(str(x) for x in min_exl3_version)
    rec_str = ".".join(str(x) for x in recommended_exl3_version)
    if installed_ver is None:
        exl3_ok = not require_exl3
        exl3_status = "missing_required" if require_exl3 else "not_installed_cpu_skip"
        below_rec: bool | None = None
    elif parsed_ver is None:
        exl3_ok = False
        exl3_status = "unparseable_version"
        below_rec = None
    else:
        exl3_ok = parsed_ver >= tuple(min_exl3_version)
        below_rec = parsed_ver < tuple(recommended_exl3_version)
        exl3_status = "ok" if exl3_ok else "below_security_floor"

    checks["exllamav3_security_floor"] = exl3_ok
    details["exllamav3_security_floor"] = {
        "installed_version": installed_ver,
        "parsed_version": list(parsed_ver) if parsed_ver is not None else None,
        "min_required": min_str,
        "recommended": rec_str,
        "require_exl3": bool(require_exl3),
        "below_recommended": below_rec,
        "status": exl3_status,
        "cves_checked": list(EXL3_SECURITY_CVES),
    }

    # ------------------------------------------------------------------
    # 8. vision_stem_coverage (#539 parity)
    # ------------------------------------------------------------------
    vision_stems: dict[str, set[str]] = {}
    vision_raw_keys = 0
    for k in headers:
        if not _is_vision_tensor_key(k):
            continue
        vision_raw_keys += 1
        stem, suf = _strip_exl3_or_hf_suffix(k)
        vision_stems.setdefault(stem, set()).add(suf)

    dangling_exl3_stems: list[dict[str, Any]] = []
    for stem, suffixes in sorted(vision_stems.items()):
        has_exl3 = any(s in (".trellis", ".suh", ".svh", ".mcg", ".mul1") for s in suffixes)
        if has_exl3 and not {".trellis", ".suh", ".svh"}.issubset(suffixes):
            dangling_exl3_stems.append({"stem": stem, "parts": sorted(suffixes)})

    vcfg = config.get("vision_config") if isinstance(config.get("vision_config"), dict) else {}
    vision_final_ln = config.get("vision_final_layernorm", vcfg.get("vision_final_layernorm"))
    resolved_expected_vision = expected_vision_keys
    if check_vision_parity and resolved_expected_vision is None and vision_final_ln is False:
        resolved_expected_vision = 394

    logical_stem_count = len(vision_stems)
    vision_ok = headers_ok and len(dangling_exl3_stems) == 0
    if check_vision_parity and resolved_expected_vision is not None:
        vision_ok = vision_ok and (logical_stem_count == int(resolved_expected_vision))

    checks["vision_stem_coverage"] = vision_ok
    details["vision_stem_coverage"] = {
        "raw_vision_keys": vision_raw_keys,
        "logical_stem_count": logical_stem_count,
        "expected_vision_keys": resolved_expected_vision,
        "vision_final_layernorm": vision_final_ln,
        "dangling_exl3_stems": dangling_exl3_stems,
        "check_vision_parity": bool(check_vision_parity),
        "header_error": header_error,
    }

    # ------------------------------------------------------------------
    # 9. peak_vram_dry_run (Linux + Windows WDDM)
    # ------------------------------------------------------------------
    vram_ok = False
    vram_detail: dict[str, Any] = {}
    try:
        spec: ModelSpec | None = None
        if adapter is not None and expanded_shapes and _is_positive_int(eff_cfg.get("hidden_size")):
            try:
                spec = adapter.spec_from_shapes(expanded_shapes, config, model_name=root.name)
            except (ValueError, KeyError, TypeError):
                spec = None
        if spec is None:
            spec = _build_fallback_spec(eff_cfg, config, headers)

        if resident_budget_gb is not None:
            resident_bytes = int(round(float(resident_budget_gb) * 1e9))
            resident_source = "explicit_budget"
        else:
            resident_bytes = _estimate_resident_bytes(spec)
            resident_source = "estimated_2.5bpw"

        ple_disk_flag = (
            bool(has_ple_disk)
            if has_ple_disk is not None
            else (any(t.is_sidecar for t in spec.tensors) or ple_layer_idx is not None)
        )
        linux_pred = predict_peak_vram_gib(
            resident_bytes,
            spec,
            kv_bits=int(kv_bits),
            context_len=int(context_len),
            has_ple_disk=ple_disk_flag,
            os_platform="linux",
        )
        win_pred = predict_peak_vram_gib(
            resident_bytes,
            spec,
            kv_bits=int(kv_bits),
            context_len=int(context_len),
            has_ple_disk=ple_disk_flag,
            os_platform="windows_wddm",
        )
        linux_gib = float(linux_pred["linux_gib"])
        win_gib = float(win_pred["windows_wddm_gib"])
        finite_ok = math.isfinite(linux_gib) and math.isfinite(win_gib)
        within_max = True
        if max_vram_gib is not None:
            mv = float(max_vram_gib)
            within_max = math.isfinite(mv) and linux_gib <= mv and win_gib <= mv
        vram_ok = finite_ok and within_max
        vram_detail = {
            "resident_bytes": resident_bytes,
            "resident_gb": round(resident_bytes / 1e9, 4),
            "resident_source": resident_source,
            "kv_bits": int(kv_bits),
            "context_len": int(context_len),
            "has_ple_disk": ple_disk_flag,
            "max_vram_gib": float(max_vram_gib) if max_vram_gib is not None else None,
            "within_max_vram": within_max,
            "linux_gib": linux_gib,
            "windows_wddm_gib": win_gib,
            "fits_12gb_linux": bool(linux_pred["fits_12gb_linux"]),
            "fits_12gb_windows": bool(win_pred["fits_12gb_windows"]),
            "fits_16gb_linux": bool(linux_pred["fits_16gb_linux"]),
            "fits_16gb_windows": bool(win_pred["fits_16gb_windows"]),
            "fits_24gb_linux": bool(linux_pred["fits_24gb_linux"]),
            "fits_24gb_windows": bool(win_pred["fits_24gb_windows"]),
            "linux": linux_pred,
            "windows_wddm": win_pred,
        }
    except (ValueError, TypeError, KeyError, RuntimeError, OverflowError) as exc:
        vram_ok = False
        vram_detail = {"error": str(exc)}

    checks["peak_vram_dry_run"] = vram_ok
    details["peak_vram_dry_run"] = vram_detail

    report: dict[str, Any] = {
        "model_dir": str(root),
        "pass": all(bool(v) for v in checks.values()),
        "checks": checks,
        "details": details,
    }
    return report


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ``hybrid-ptq inspect-hf``."""
    ap = argparse.ArgumentParser(
        description="Header-only CPU preflight inspector for HF/EXL3 checkpoints."
    )
    ap.add_argument("--model-dir", required=True, help="HF or EXL3 checkpoint directory")
    ap.add_argument("--adapter", default=None, help="explicit adapter name (default: auto-detect)")
    ap.add_argument(
        "--resident-budget-gb",
        type=float,
        default=None,
        help="resident VRAM budget in GB for peak VRAM dry-run",
    )
    ap.add_argument("--kv-bits", type=int, default=4, choices=(4, 8, 16))
    ap.add_argument("--context-len", type=int, default=8192)
    ap.add_argument(
        "--max-vram-gib",
        type=float,
        default=None,
        help="optional peak VRAM ceiling (GiB); fails peak_vram_dry_run if exceeded",
    )
    ap.add_argument(
        "--require-exl3",
        action="store_true",
        default=False,
        help="fail exllamav3_security_floor when exllamav3 is not installed",
    )
    ap.add_argument(
        "--expected-vision-keys",
        type=int,
        default=None,
        help="expected logical vision/projector stem count (#539 parity check)",
    )
    ap.add_argument(
        "--out",
        default=None,
        help="optional path to write the JSON report atomically",
    )
    args = ap.parse_args(argv)

    report = inspect_hf_dir(
        args.model_dir,
        adapter_name=args.adapter,
        resident_budget_gb=args.resident_budget_gb,
        kv_bits=args.kv_bits,
        context_len=args.context_len,
        max_vram_gib=args.max_vram_gib,
        require_exl3=bool(args.require_exl3),
        expected_vision_keys=args.expected_vision_keys,
    )
    text = json.dumps(report, indent=2)
    if args.out:
        atomic_write_text(args.out, text + "\n")
    print(text)
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
