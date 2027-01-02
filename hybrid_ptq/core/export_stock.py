"""Stock EXL3 export: fold suh_mult -> .suh, patch svh/norms, verify stock load + accounting.

All exported tensors use stock ExLlamaV3 (v1.7.6) ``mul1`` EXL3 keys (.trellis/.suh/.svh/.mcg/
.mul1).  Zero custom kernels or custom tensor names.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
from pathlib import Path

from .atomic_io import atomic_copy_file, atomic_save_file, atomic_write_text, safe_rmtree
from .kld_utils import mask_padded_vocab

DTYPE_BYTES = {
    "BOOL": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I8": 1,
    "U8": 1,
    "F16": 2,
    "BF16": 2,
    "I16": 2,
    "U16": 2,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "F64": 8,
    "I64": 8,
}
EXL3_SUFFIXES = (".trellis", ".suh", ".svh", ".mcg", ".mul1")
# Stock ExLlamaV3 >= v1.7.6 n-gram/PLE metadata suffixes (conversion/ngram.py).
STOCK_PLE_SUFFIXES = (
    ".signs",
    ".head_bias",
    ".head_offsets",
    ".head_vocab_sizes",
    ".ngram_heads_offsets",
    ".ngram_heads_vocab_sizes",
    ".layer_multipliers",
)
# Stock ExLlamaV3 Nemotron/Mamba-2 non-quantized parameter suffixes.
STOCK_NEMOTRON_SUFFIXES = (
    ".D",
    ".e_score_correction_bias",
    ".summary_idxs",
)
STOCK_TENSOR_SUFFIXES = (
    set(EXL3_SUFFIXES)
    | {
        ".weight",
        ".bias",
        ".scales",
        ".scale",
        ".A_log",
        ".dt_bias",
    }
    | set(STOCK_PLE_SUFFIXES)
    | set(STOCK_NEMOTRON_SUFFIXES)
)


def is_ple_sidecar_key(key: str) -> bool:
    """Unified PLE n-gram sidecar key predicate shared by export_stock and adapters."""
    if ".ngram_embedding" in key:
        return True
    if any(
        key.endswith(s)
        for s in (
            ".ngram_heads_offsets",
            ".ngram_heads_vocab_sizes",
            ".head_offsets",
            ".head_vocab_sizes",
            ".head_bias",
            ".layer_multipliers",
            ".signs",
        )
    ):
        return (
            ".ple_embedding." in key
            or ".ngram_embedding" in key
            or key.endswith(
                (
                    ".ngram_heads_offsets",
                    ".ngram_heads_vocab_sizes",
                    ".head_offsets",
                    ".head_vocab_sizes",
                    ".head_bias",
                    ".layer_multipliers",
                    ".signs",
                )
            )
        )
    return False


def is_stock_tensor_key(key: str) -> bool:
    if key.endswith("_state") or "custom" in key.lower() or key.endswith(".h"):
        return False
    return any(key.endswith(s) for s in STOCK_TENSOR_SUFFIXES)


def group_of(key: str) -> str:
    if key.startswith(
        (
            "model.visual.",
            "visual.",
            "vision_model.",
            "model.vision_model.",
            "mlp1.",
            "model.mlp1.",
            "vision_projector.",
            "model.vision_projector.",
        )
    ):
        return "vision"
    if key.startswith(("mtp.", "model.mtp.", "language_model.mtp.", "model.language_model.mtp.")):
        return "mtp"
    if key.startswith(
        (
            "lm_head",
            "language_model.lm_head",
            "model.language_model.lm_head",
        )
    ):
        return "lm_head"
    if "embed_tokens" in key or "backbone.embeddings" in key:
        return "embed"
    if is_ple_sidecar_key(key):
        return "ngram_sidecar"
    return "text_trunk"


def _dtype_size(dtype: str, key: str) -> int:
    if dtype not in DTYPE_BYTES:
        raise ValueError(f"unknown safetensors dtype {dtype!r} for tensor {key!r}")
    return DTYPE_BYTES[dtype]


def analyze_exl3(model_dir: str | Path) -> dict:
    """Exact EXL3 safetensors accounting (text file, resident VRAM excl host embed, BPW)."""
    from safetensors import safe_open

    model_dir = str(model_dir)
    files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"no .safetensors files found in {model_dir}")
    by_group = {
        k: {"bytes": 0, "params": 0}
        for k in ("text_trunk", "embed", "lm_head", "mtp", "vision", "ngram_sidecar")
    }
    file_meta = []
    exl3_bases: dict[str, dict[str, tuple[str, int, tuple[int, ...]]]] = {}
    base_file_md: dict[str, dict] = {}
    n_tensors = 0
    for f in files:
        metas = []
        with safe_open(f, framework="pt", device="cpu") as sf:
            fmd = sf.metadata() or {}
            for k in sf.keys():
                sl = sf.get_slice(k)
                dt = sl.get_dtype()
                shp = tuple(int(x) for x in sl.get_shape())
                n = 1
                for x in shp:
                    n *= x
                metas.append((k, dt, n))
                if k.endswith(EXL3_SUFFIXES):
                    base, part = k.rsplit(".", 1)
                    exl3_bases.setdefault(base, {})[part] = (dt, n, shp)
                    if base not in base_file_md:
                        base_file_md[base] = fmd
        n_tensors += len(metas)
        file_meta.append((f, metas))
    counted = set()
    for _f, metas in file_meta:
        for k, dt, n in metas:
            if k.endswith(EXL3_SUFFIXES):
                base = k.rsplit(".", 1)[0]
                if base in counted:
                    continue
                counted.add(base)
                parts = exl3_bases[base]
                g = group_of(base)
                if g == "ngram_sidecar":
                    fmd = base_file_md.get(base, {})
                    trellis_info = parts.get("trellis")
                    if ".shard_" in base and "row_dim" in fmd:
                        if trellis_info is not None and len(trellis_info[2]) >= 1:
                            params = int(trellis_info[2][0]) * int(fmd["row_dim"])
                        elif "shard_rows" in fmd:
                            params = int(fmd["shard_rows"]) * int(fmd["row_dim"])
                        else:
                            params = trellis_info[1] if trellis_info is not None else 0
                    elif "rows" in fmd and "row_dim" in fmd:
                        params = int(fmd["rows"]) * int(fmd["row_dim"])
                    elif "suh" in parts and "svh" in parts:
                        params = parts["suh"][1] * parts["svh"][1]
                    else:
                        params = trellis_info[1] if trellis_info is not None else 0
                else:
                    if "suh" not in parts or "svh" not in parts:
                        raise ValueError(
                            f"non-sidecar EXL3 base {base!r} missing required .suh or .svh "
                            f"(found parts: {sorted(parts)})"
                        )
                    params = parts["suh"][1] * parts["svh"][1]
                total_b = sum(
                    _dtype_size(dt2, f"{base}.{p2}") * n2 for p2, (dt2, n2, _shp2) in parts.items()
                )
                by_group[g]["bytes"] += total_b
                by_group[g]["params"] += params
            else:
                g = group_of(k)
                by_group[g]["bytes"] += _dtype_size(dt, k) * n
                by_group[g]["params"] += n
    text_bytes_excl_mtp = (
        by_group["text_trunk"]["bytes"] + by_group["embed"]["bytes"] + by_group["lm_head"]["bytes"]
    )
    text_bytes_incl_mtp = text_bytes_excl_mtp + by_group["mtp"]["bytes"]
    text_params_excl_mtp = (
        by_group["text_trunk"]["params"]
        + by_group["embed"]["params"]
        + by_group["lm_head"]["params"]
    )
    text_params_incl_mtp = text_params_excl_mtp + by_group["mtp"]["params"]
    nonembed_params = by_group["text_trunk"]["params"] + by_group["lm_head"]["params"]
    resident_bytes = text_bytes_excl_mtp - by_group["embed"]["bytes"]
    ngram_bytes = by_group["ngram_sidecar"]["bytes"]
    return {
        "model_dir": model_dir,
        "n_safetensors": len(files),
        "n_tensors": n_tensors,
        "bytes_by_group": {k: v["bytes"] for k, v in by_group.items()},
        "params_by_group": {k: v["params"] for k, v in by_group.items()},
        "text_file_gb_excl_mtp": round(text_bytes_excl_mtp / 1e9, 4),
        "text_file_gb_incl_mtp": round(text_bytes_incl_mtp / 1e9, 4),
        "text_file_gb_incl_vision": round(
            (sum(v["bytes"] for v in by_group.values()) - ngram_bytes) / 1e9, 4
        ),
        "ngram_sidecar_gb_excluded": round(ngram_bytes / 1e9, 4),
        "all_files_gb_incl_ngram_sidecar": round(
            sum(v["bytes"] for v in by_group.values()) / 1e9, 4
        ),
        "resident_gb_excl_mtp_host_embed": round(resident_bytes / 1e9, 4),
        "text_params_excl_mtp": text_params_excl_mtp,
        "text_params_incl_mtp": text_params_incl_mtp,
        "nonembed_params": nonembed_params,
        "bpw_text_excl_mtp": round(8.0 * text_bytes_excl_mtp / max(text_params_excl_mtp, 1), 4),
        "bpw_text_incl_mtp": round(8.0 * text_bytes_incl_mtp / max(text_params_incl_mtp, 1), 4),
        "bpw_nonembed_excl_mtp": round(8.0 * resident_bytes / max(nonembed_params, 1), 4),
        "bpw_all_host_embed_zero_excl_mtp": round(
            8.0 * (text_bytes_excl_mtp - by_group["embed"]["bytes"]) / max(text_params_excl_mtp, 1),
            4,
        ),
    }


def fold_suh(suh, suh_mult):
    """Fold the 2-sided FP32 suh_mult into saved .suh (stock EXL3 has only one suh vector)."""
    import torch

    if suh.ndim != 1:
        raise ValueError(f"fold_suh requires 1-D suh tensor, got shape {tuple(suh.shape)}")
    if tuple(suh_mult.shape) != tuple(suh.shape):
        raise ValueError(
            f"fold_suh shape mismatch: suh_mult {tuple(suh_mult.shape)} != suh {tuple(suh.shape)}"
        )
    out = (suh.float() * suh_mult.detach().float().cpu()).to(suh.dtype).contiguous()
    if not torch.isfinite(out.float()).all().item():
        raise ValueError("fold_suh produced non-finite values (e.g. FP16 overflow)")
    return out


def export_patched_model(
    src_dir: str | Path,
    out_dir: str | Path,
    exl3_modules: dict,
    norm_modules: dict,
    hardlink_unpatched: bool = False,
) -> int:
    """Copy EXL3 model and patch svh, fold suh_mult into suh, patch norms atomically.

    Patched shards are read directly from ``src_dir`` and written via ``atomic_save_file``
    (avoiding redundant 4 GB pre-copies). Unpatched shards (such as the 20.8 GB Qwen4 PLE
    sidecar) default to safe atomic copy so ``src_dir`` can never be mutated via a shared
    inode; opt into ``hardlink_unpatched=True`` on POSIX to save disk space safely (marked
    read-only on POSIX only — never on Windows NTFS where read-only breaks ``rmtree``).
    """
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file

    if not exl3_modules and not norm_modules:
        raise ValueError("export_patched_model requires at least one exl3 or norm module to patch")
    src_path = Path(src_dir).resolve()
    out_path = Path(out_dir).resolve()
    if out_path.is_relative_to(src_path):
        raise ValueError(f"export out_dir ({out_path}) must not be inside src_dir ({src_path})")
    src_dir = str(src_dir)
    out_dir = str(out_dir)
    if os.path.exists(out_dir):
        raise FileExistsError(f"export out_dir exists: {out_dir}")
    os.makedirs(out_dir)
    expected_keys = set()
    for key, mod in exl3_modules.items():
        expected_keys.add(key + ".svh")
        if hasattr(mod, "suh_mult"):
            expected_keys.add(key + ".suh")
    expected_keys.update(norm_modules.keys())
    target_keys = set()
    for key in exl3_modules:
        target_keys.add(key + ".svh")
        target_keys.add(key + ".suh")
    target_keys.update(norm_modules.keys())
    patched = 0
    matched_keys: set[str] = set()
    try:
        for name in sorted(os.listdir(src_dir)):
            s = os.path.join(src_dir, name)
            dpath = os.path.join(out_dir, name)
            if os.path.isdir(s):
                shutil.copytree(s, dpath)
                continue
            if not name.endswith(".safetensors"):
                atomic_copy_file(s, dpath)
                continue
            with safe_open(s, framework="pt", device="cpu") as sf:
                keys = set(sf.keys())
                meta = sf.metadata()
            if not (keys & target_keys):
                if hardlink_unpatched and os.name != "nt":
                    try:
                        os.link(s, dpath)
                        os.chmod(dpath, 0o444)
                        continue
                    except OSError:
                        pass
                atomic_copy_file(s, dpath)
                continue
            # Read directly from source shard `s` and write patched shard atomically to `dpath`.
            d = load_file(s)
            changed = False
            for key, mod in exl3_modules.items():
                sk = key + ".svh"
                if sk in d:
                    orig_dtype = d[sk].dtype
                    val = mod.svh.detach().float().to(orig_dtype).cpu().contiguous()
                    if val.shape != d[sk].shape:
                        raise ValueError(
                            f"shape mismatch for {sk}: patched {tuple(val.shape)} != {tuple(d[sk].shape)}"
                        )
                    if not torch.isfinite(val.float()).all().item():
                        raise ValueError(f"non-finite patched tensor before export: {sk}")
                    d[sk] = val
                    changed = True
                    patched += 1
                    matched_keys.add(sk)
                suk = key + ".suh"
                if suk in d and hasattr(mod, "suh_mult"):
                    val = fold_suh(d[suk], mod.suh_mult)
                    if val.shape != d[suk].shape:
                        raise ValueError(
                            f"shape mismatch for {suk}: patched {tuple(val.shape)} != {tuple(d[suk].shape)}"
                        )
                    if not torch.isfinite(val.float()).all().item():
                        raise ValueError(f"non-finite patched tensor before export: {suk}")
                    d[suk] = val
                    changed = True
                    patched += 1
                    matched_keys.add(suk)
            for key, mod in norm_modules.items():
                if key in d:
                    orig_dtype = d[key].dtype
                    val = mod.weight.detach().float().to(orig_dtype).cpu().contiguous()
                    if val.shape != d[key].shape:
                        raise ValueError(
                            f"shape mismatch for {key}: patched {tuple(val.shape)} != {tuple(d[key].shape)}"
                        )
                    if not torch.isfinite(val.float()).all().item():
                        raise ValueError(f"non-finite patched tensor before export: {key}")
                    d[key] = val
                    changed = True
                    patched += 1
                    matched_keys.add(key)
            if changed:
                atomic_save_file(d, dpath, metadata=meta)
            else:
                atomic_copy_file(s, dpath)
            del d
        missing = sorted(expected_keys - matched_keys)
        if patched == 0 or missing:
            raise ValueError(
                f"export_patched_model matched {patched} tensors; "
                f"{len(missing)} expected key(s) missing from {src_dir}: {missing[:5]}"
            )
    except Exception:
        safe_rmtree(out_dir, ignore_errors=True)
        raise
    return patched


def verify_stock_load(
    model_dir: str | Path,
    device: str = "cuda:0",
    test_forward: bool = True,
    expected_recurrent_layers: int | None = None,
    trust_remote_code: bool = False,
    valid_vocab: int | None = None,
) -> dict:
    """Load exported model with stock ExLlamaV3; verify stock keys and FP32 GDN state."""
    import torch
    from exllamav3 import Config, Model
    from safetensors import safe_open

    from . import fp32_state

    model_dir = str(model_dir)
    # Stock EXL3 tensor suffixes only: no custom tensors / custom kernel artifacts.
    files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    custom = []
    for f in files:
        with safe_open(f, framework="pt", device="cpu") as sf:
            for k in sf.keys():
                if not is_stock_tensor_key(k):
                    custom.append(k)
    if custom:
        raise RuntimeError(f"non-stock tensor keys found in export: {custom[:5]}")
    config = Config.from_directory(model_dir)
    model = Model.from_config(config)
    cache = None
    if test_forward:
        from exllamav3 import Cache

        cache = Cache(
            model, max_num_tokens=256, max_batch_size=1, **fp32_state.exllamav3_cache_kwargs()
        )
    model.load(device)
    info = {
        "model_dir": model_dir,
        "exllamav3_version": get_exllamav3_version(),
        "n_files": len(files),
        "custom_keys": custom,
        "recurrent_dtype": None,
    }
    if test_forward:
        from transformers import AutoTokenizer

        try:
            tok = AutoTokenizer.from_pretrained(  # nosec B615
                model_dir, trust_remote_code=bool(trust_remote_code)
            )
        except Exception as exc:
            if not trust_remote_code:
                raise ValueError(
                    f"failed to load tokenizer from {model_dir} with trust_remote_code=False "
                    f"({exc}); if this checkpoint uses custom tokenizer code (e.g. Qwen4), "
                    "audit the repo and re-run with --trust-remote-code"
                ) from exc
            raise
        ids = tok("The quick brown fox jumps over", return_tensors="pt")["input_ids"].to(device)
        with torch.inference_mode():
            state = cache.get_new_state()
        try:
            with torch.no_grad():
                out = model.forward(
                    ids,
                    {
                        "attn_mode": "flash_attn",
                        "cache": cache,
                        "batch_shape": (1, 256),
                        "past_len": 0,
                        "recurrent_states": [state],
                    },
                )
        finally:
            with torch.inference_mode():
                cache.release_state(state)
        if out is None or not torch.isfinite(out.float()).all().item():
            raise RuntimeError("stock load forward produced non-finite output")
        try:
            rec_dtypes = fp32_state.assert_exllamav3_cache_fp32(cache, context=model_dir)
        except AssertionError as exc:
            raise RuntimeError(str(exc)) from exc
        uniq = sorted(set(rec_dtypes.values()))
        if uniq != ["torch.float32"]:
            raise RuntimeError(f"stock load recurrent_state dtypes {uniq} != torch.float32")
        info["recurrent_dtype"] = "torch.float32"
        info["recurrent_state_layers"] = len(rec_dtypes)
        if expected_recurrent_layers is not None:
            if len(rec_dtypes) != int(expected_recurrent_layers):
                raise RuntimeError(
                    f"stock load recurrent layers {len(rec_dtypes)} != expected {expected_recurrent_layers}"
                )
            info["recurrent_state_layers_expected"] = int(expected_recurrent_layers)
        if out.dim() == 3:
            smoke_logits = mask_padded_vocab(out[0, -1].float(), valid_vocab)
            info["forward_smoke_top1"] = int(smoke_logits.argmax().item())
            info["forward_ok"] = True
    del model
    return info


def get_exllamav3_version() -> str | None:
    try:
        from importlib.metadata import PackageNotFoundError, version

        return version("exllamav3")
    except (ImportError, PackageNotFoundError):
        try:
            import shutil
            import subprocess

            import exllamav3
            from exllamav3 import version as vmod

            ver = getattr(vmod, "__version__", None) or getattr(exllamav3, "__version__", None)
            if ver:
                return str(ver)
            git_exe = shutil.which("git")
            if not git_exe:
                return None
            src_dir = Path(exllamav3.__file__).resolve().parents[1]
            return subprocess.check_output(  # noqa: S603
                [git_exe, "-C", str(src_dir), "describe", "--tags", "--always"],
                text=True,
            ).strip()
        except (ImportError, OSError, subprocess.SubprocessError, AttributeError, ValueError):
            return None


_get_exllamav3_version = get_exllamav3_version


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--resident-cap-gb", type=float, default=None)
    ap.add_argument("--expected-recurrent-layers", type=int, default=None)
    ap.add_argument(
        "--trust-remote-code",
        action="store_true",
        default=False,
        help="allow executing custom tokenizer code from model-dir (audit repo first)",
    )
    args = ap.parse_args(argv)
    res = analyze_exl3(args.model_dir)
    if args.resident_cap_gb is not None:
        res["resident_cap_gb"] = float(args.resident_cap_gb)
        res["resident_cap_ok"] = bool(
            res["resident_gb_excl_mtp_host_embed"] <= args.resident_cap_gb + 1e-9
        )
    if args.verify:
        res["verify"] = verify_stock_load(
            args.model_dir,
            device=args.device,
            expected_recurrent_layers=args.expected_recurrent_layers,
            trust_remote_code=bool(args.trust_remote_code),
        )
    print(json.dumps(res, indent=1))
    if args.out:
        atomic_write_text(args.out, json.dumps(res, indent=1))
    if args.resident_cap_gb is not None and not res["resident_cap_ok"]:
        raise ValueError(
            f"resident {res['resident_gb_excl_mtp_host_embed']} GB > cap {args.resident_cap_gb}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
