"""Read tensor shapes from safetensors headers without loading tensor data."""

from __future__ import annotations

import json
from pathlib import Path

_EXL3_PARTS = (".trellis", ".suh", ".svh", ".mcg", ".mul1", ".scale")


def read_safetensors_shapes(model_dir: str | Path) -> dict[str, tuple[int, ...]]:
    """Return {tensor_name: shape} across safetensors shards in model_dir.

    When ``model.safetensors.index.json`` is present, only the indexed shards are opened
    (and every shard path is verified to remain inside ``model_dir`` to block traversal).
    Only reads headers (safe_open + get_slice), so 50+ GB checkpoints cost milliseconds.
    """
    from safetensors import safe_open

    model_dir = Path(model_dir)
    root_resolved = model_dir.resolve()
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        idx_data = json.loads(index_path.read_text(encoding="utf-8"))
        wmap = idx_data.get("weight_map") if isinstance(idx_data, dict) else None
        if not isinstance(wmap, dict) or not wmap:
            raise ValueError(f"invalid or empty weight_map in {index_path}")
        shard_names = sorted({str(v) for v in wmap.values()})
        files: list[Path] = []
        for sname in shard_names:
            sp_rel = Path(sname)
            if not sname or sp_rel.is_absolute() or ".." in sp_rel.parts or "\\" in sname:
                raise ValueError(f"safetensors index shard path escapes model_dir: {sname!r}")
            raw_sp = model_dir / sp_rel
            if not raw_sp.parent.resolve().is_relative_to(root_resolved):
                raise ValueError(f"safetensors index shard path escapes model_dir: {sname!r}")
            if not raw_sp.is_file():
                raise FileNotFoundError(f"indexed safetensors shard missing: {raw_sp}")
            files.append(raw_sp)
    else:
        files = sorted(model_dir.glob("*.safetensors"))
    out: dict[str, tuple[int, ...]] = {}
    if not files:
        return out
    for f in files:
        # `framework="pt"` without device loads only the header/index.
        with safe_open(str(f), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                try:
                    shape = tuple(sf.get_slice(k).get_shape())
                except (AttributeError, RuntimeError, ValueError):
                    shape = tuple(sf.get_tensor(k).shape)
                if k in out and out[k] != shape:
                    raise ValueError(
                        f"conflicting shapes for duplicate tensor {k!r}: {out[k]} vs {shape}"
                    )
                out[k] = shape
    return out


def linear_shapes_from_headers(
    headers: dict[str, tuple[int, ...]], adapter
) -> dict[str, tuple[int, ...]]:
    """Extract 2-D linear shapes keyed by normalized ExLlamaV3 base key.

    Supports both:
      * HF checkpoints: ``<base>.weight`` with 2-D shape [out, in]
      * EXL3 checkpoints: ``<base>.suh`` [in] + ``<base>.svh`` [out]
    Norms (1-D), embeddings and non-quantizable guards are excluded later by the adapter.
    """
    shapes: dict[str, tuple[int, ...]] = {}
    # HF-style .weight tensors
    for k, shp in headers.items():
        if not k.endswith(".weight") or len(shp) != 2:
            continue
        base = adapter.normalize_key(k[: -len(".weight")])
        if (
            adapter.is_embed_key(base)
            or adapter.is_norm_key(base)
            or adapter.is_fp32_guard_key(base)
        ):
            continue
        # store HF orientation (out, in) as-is; adapter only needs total params + role
        shapes[base] = tuple(int(x) for x in shp)
    # EXL3-style (suh, svh) pairs
    bases: dict[str, dict[str, tuple[int, ...]]] = {}
    for k, shp in headers.items():
        for suf in (".suh", ".svh", ".trellis", ".mcg", ".mul1"):
            if k.endswith(suf):
                base = adapter.normalize_key(k[: -len(suf)])
                bases.setdefault(base, {})[suf] = tuple(int(x) for x in shp)
                break
    for base, parts in bases.items():
        if base in shapes:
            continue
        suh = parts.get(".suh")
        svh = parts.get(".svh")
        if suh and svh and len(suh) == 1 and len(svh) == 1:
            if adapter.is_embed_key(base) or adapter.is_fp32_guard_key(base):
                continue
            shapes[base] = (int(svh[0]), int(suh[0]))
    # HF stacked/fused expert tensors (e.g. Qwen4 [experts, out, in] with no .weight suffix)
    expanded_sources: set[str] = set()
    for k, shp in headers.items():
        if len(shp) != 3 or any(k.endswith(s) for s in _EXL3_PARTS):
            continue
        base = adapter.normalize_key(k[: -len(".weight")] if k.endswith(".weight") else k)
        expanded = adapter.expand_stacked_weight(base, tuple(int(x) for x in shp))
        if expanded:
            shapes.update(expanded)
            expanded_sources.add(k)
            expanded_sources.add(base)
    # Embedding / lm_head identity + non-linear 1-D/3-D tensors (norms, conv1d, A_log, dt_bias)
    for k, shp in headers.items():
        if k in expanded_sources or any(k.endswith(s) for s in _EXL3_PARTS):
            continue
        base = adapter.normalize_key(k[: -len(".weight")] if k.endswith(".weight") else k)
        if base in expanded_sources:
            continue
        if adapter.is_embed_key(base) or adapter.is_head_key(base):
            shapes.setdefault(base, tuple(int(x) for x in shp))
        elif base not in shapes:
            shapes.setdefault(base, tuple(int(x) for x in shp))
    return shapes
