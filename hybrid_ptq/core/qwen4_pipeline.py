"""Qwen4-35B-A3B stock ExLlamaV3 v1.7.6 preparation, clean Hessian capture, and conversion.

Pipeline:
  1. prepare-ngram: quantize the Layer-2 PLE n-gram sidecar at 8-bit (mul1 trellis,
     ~20.8 GB, 0 B GPU VRAM) into ``out_dir/ngram_embedding.safetensors``.
  2. capture-hessians: deterministic teacher-forced Hessian capture with 2K-token rows.
     Every module is loaded unquantized, Hessians are accumulated with the stock
     all-expert calibration path (unweighted per-expert H_in; no routing-weight g^2),
     and the hidden state advances through the unquantized teacher (never quantized X_q).
     Routed expert gate/up inputs are identical across experts under all-expert
     calibration, so one shared per-layer H is stored; every routed expert down
     projection gets its own per-expert H_in.  Hessians are stored compactly (packed
     upper triangle) in ``hessian_dir`` and served to ExLlamaV3 through a patched
     ``get_H_data`` so conversion performs no calibration forward passes.
  3. convert: run stock ExLlamaV3 v1.7.6 convert_model with the DP recipe, ``-ngb 8``,
     ``-hb >=6``, ``-eb 16``, ``-mb 5``, ``-vb 6``, ``mul1``.  The dump-stock v1.7.6
     Qwen4 builder does not pass ``qmap`` to its PLE key/value projections; we inject
     ``qmap='block.ple'`` only at model-construction time so those two stock Linear
     modules are quantized to EXL3 tensors (stock runtime loads them unchanged).
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import inspect
import json
import math
import os
import tempfile
import time
from pathlib import Path

from .atomic_io import atomic_save_file, atomic_torch_save, atomic_write_text, safe_rmtree
from .export_stock import analyze_exl3

EXPECTED_EXLLAMAV3 = "1.7.6"
QWEN4_1207_MTP_COMMIT = "c93e56b887"


def _require_exllamav3_floor() -> dict:
    """Enforce ExLlamaV3 >= ``EXPECTED_EXLLAMAV3`` (accepting 1.8.0+) before Qwen4 pipeline steps."""
    from . import convert_exl3

    info = convert_exl3.check_exllamav3_api(expected=EXPECTED_EXLLAMAV3)
    if info.get("version_mismatch"):
        raise RuntimeError(
            f"ExLlamaV3 version {info.get('version')!r} is below required floor "
            f">={EXPECTED_EXLLAMAV3}; upgrade exllamav3 before running Qwen4 pipeline"
        )
    return info


def check_qwen4_mtp_snapshot(hf_dir: str | Path) -> dict:
    """Read-only metadata check for the Qwen4 1207 MTP snapshot commit (``c93e56b887``)."""
    d = Path(hf_dir)
    detected_commit: str | None = None
    source: str | None = None
    has_mtp_config = False

    cfg_path = d / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
            if isinstance(tc, dict):
                n_mtp = tc.get("num_nextn_predict_layers")
                has_mtp_config = bool(
                    (n_mtp is not None and int(n_mtp) > 0)
                    or any("mtp" in str(k).lower() for k in tc)
                )
            for k in ("_commit_hash", "commit_hash", "revision"):
                val = cfg.get(k)
                if isinstance(val, str) and val.strip():
                    detected_commit = val.strip()
                    source = f"config.json:{k}"
                    break
        except (OSError, ValueError, TypeError):
            detected_commit = None

    if detected_commit is None:
        head_file = d / ".git" / "HEAD"
        if head_file.is_file():
            try:
                head_txt = head_file.read_text(encoding="utf-8").strip()
                if head_txt.startswith("ref: "):
                    ref_rel = head_txt[5:].strip()
                    ref_path = d / ".git" / ref_rel
                    if ref_path.is_file():
                        detected_commit = ref_path.read_text(encoding="utf-8").strip()
                        source = f".git/{ref_rel}"
                elif head_txt:
                    detected_commit = head_txt
                    source = ".git/HEAD"
            except OSError:
                detected_commit = None

    if detected_commit is None:
        # Check HF cache layout: .../snapshots/<commit>
        parts = d.resolve().parts
        if "snapshots" in parts:
            idx = len(parts) - 1 - parts[::-1].index("snapshots")
            if idx + 1 < len(parts):
                detected_commit = parts[idx + 1]
                source = "hf_snapshots_path"
        elif (d / "refs" / "main").is_file():
            try:
                detected_commit = (d / "refs" / "main").read_text(encoding="utf-8").strip()
                source = "refs/main"
            except OSError:
                detected_commit = None

    matches: bool | None = None
    if detected_commit:
        matches = detected_commit.lower().startswith(QWEN4_1207_MTP_COMMIT.lower())

    return {
        "hf_dir": str(d),
        "exists": d.is_dir(),
        "expected_commit": QWEN4_1207_MTP_COMMIT,
        "detected_commit": detected_commit,
        "matches_1207_mtp": matches,
        "has_mtp_config": has_mtp_config,
        "source": source,
    }


def log(msg: str, prefix: str = "qwen4") -> None:
    print(f"[{prefix} {time.strftime('%H:%M:%S')}] {msg}", flush=True)


@contextlib.contextmanager
def qwen4_ple_quant_patch():
    """Inject qmap into Qwen4's PLE key/value projections during conversion/capture.

    ExLlamaV3 v1.7.6 constructs PLELayer without qmap, leaving the two projections in
    FP16.  Setting qmap makes them budgeted/quantized stock EXL3 linears; no tensor key,
    kernel, or runtime loader change is introduced (stock Linear.load loads EXL3).
    """
    import exllamav3.architecture.qwen4_exp as q4

    if not hasattr(q4, "PLELayer"):
        raise RuntimeError("exllamav3.architecture.qwen4_exp has no PLELayer class to patch")
    orig_ple = q4.PLELayer
    sig = inspect.signature(orig_ple.__init__)

    class PatchedPLELayer(orig_ple):
        def __init__(self, *args, **kwargs):
            if "qmap" in sig.parameters:
                try:
                    bound = sig.bind_partial(self, *args, **kwargs)
                    if bound.arguments.get("qmap") is None and "qmap" not in bound.arguments:
                        kwargs["qmap"] = "block.ple"
                except TypeError:
                    if kwargs.get("qmap") is None:
                        kwargs["qmap"] = "block.ple"
            super().__init__(*args, **kwargs)

        def forward_streams(self, streams, token_history, params, conv_state=None):
            # ExLlamaV3's fused ext.ple_forward_streams fast path activates when
            # key_proj/value_proj have quant_type == "fp16" and bypasses Linear.forward,
            # dropping capture_H["block.ple"] during online conversion. Temporarily clear
            # quant_type whenever "capture" is active so the reference op-by-op path runs.
            if isinstance(params, dict) and "capture" in params:
                kp = getattr(self, "key_proj", None)
                vp = getattr(self, "value_proj", None)
                prev_k = getattr(kp, "quant_type", None) if kp is not None else None
                prev_v = getattr(vp, "quant_type", None) if vp is not None else None
                try:
                    if kp is not None:
                        kp.quant_type = None
                    if vp is not None:
                        vp.quant_type = None
                    return super().forward_streams(streams, token_history, params, conv_state)
                finally:
                    if kp is not None:
                        kp.quant_type = prev_k
                    if vp is not None:
                        vp.quant_type = prev_v
            return super().forward_streams(streams, token_history, params, conv_state)

    q4.PLELayer = PatchedPLELayer
    try:
        yield
    finally:
        q4.PLELayer = orig_ple


def validate_qwen4_convert_args(
    bits: float,
    head_bits: float,
    mtp_bits: float,
    embed_bits: float,
    vision_bits: float,
    ngram_bits: int,
    codebook: str = "mul1",
    allow_below_floor: bool = False,
) -> None:
    if codebook != "mul1":
        raise ValueError(f"only stock mul1 codebook allowed, got {codebook!r}")
    bf = float(bits)
    hb = float(head_bits)
    mb = float(mtp_bits)
    eb = float(embed_bits)
    vb = float(vision_bits)
    if isinstance(ngram_bits, bool):
        raise ValueError(f"PLE n-gram bits must be an integer in [1, 8], got {ngram_bits!r}")
    nb = float(ngram_bits)
    if not math.isfinite(hb) or hb <= 0.0 or (not allow_below_floor and hb < 6.0 - 1e-9):
        raise ValueError(f"lm_head floor violated: -hb {head_bits} < 6")
    if not math.isfinite(eb) or abs(eb - 16.0) > 1e-9:
        raise ValueError(f"embed must be host BF16 (-eb 16), got {embed_bits}")
    if not math.isfinite(mb) or mb < 5.0 - 1e-9:
        raise ValueError(f"MTP floor violated: -mb {mtp_bits} < 5")
    if not math.isfinite(vb) or abs(vb - 6.0) > 1e-9:
        raise ValueError(f"vision must be 6-bit offloaded (-vb 6), got {vision_bits}")
    if not math.isfinite(nb) or abs(nb - round(nb)) > 1e-9 or not (1 <= int(round(nb)) <= 8):
        raise ValueError(f"PLE n-gram sidecar -ngb must be an integer in [1, 8], got {ngram_bits}")
    if not math.isfinite(bf) or bf <= 0.0:
        raise ValueError(f"invalid trunk bits {bits}")


def _expected_ngram_prefix_from_config(hf_dir: str | Path) -> str:
    """Derive 0-indexed PLE n-gram prefix via Qwen4MoeAdapter.ple_ngram_prefix."""
    from ..adapters.qwen4_moe import Qwen4MoeAdapter

    adapter = Qwen4MoeAdapter()
    cfg_path = Path(hf_dir) / "config.json"
    if cfg_path.is_file():
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            return adapter.ple_ngram_prefix(raw if isinstance(raw, dict) else None)
        except (OSError, ValueError, TypeError):
            return adapter.ple_ngram_prefix(None)
    return adapter.ple_ngram_prefix(None)


def _ngram_file_ok(path: Path, expected_prefix: str, expected_bits: int = 8) -> bool:
    if not path.exists():
        return False
    st_size = path.stat().st_size
    if st_size < 1024:
        return False
    try:
        import struct

        with open(path, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            if hlen == 0 or hlen > 100 * 1024 * 1024 or 8 + hlen > st_size:
                return False
            hdr = json.loads(f.read(hlen))
        md = hdr.get("__metadata__", {})
        if md.get("format") != "exl3_ngram_trellis" or int(md.get("K", 0)) != int(expected_bits):
            return False
        max_offset = 0
        for k, v in hdr.items():
            if k == "__metadata__" or not isinstance(v, dict):
                continue
            offs = v.get("data_offsets")
            if isinstance(offs, list) and len(offs) == 2:
                max_offset = max(max_offset, int(offs[1]))
        if 8 + hlen + max_offset != st_size:
            return False
        keys = set(hdr.keys())
        return (f"{expected_prefix}.trellis" in keys) or (
            f"{expected_prefix}.shard_0.trellis" in keys
        )
    except (OSError, ValueError, TypeError, KeyError, struct.error):
        return False


def prepare_ngram_file(
    hf_dir: str,
    out_dir: str,
    ngram_bits: int = 8,
    device: int = 0,
    force: bool = False,
    cs_search: int | None = None,
) -> str:
    """Quantize the PLE n-gram sidecar at ``ngram_bits`` into out_dir/ngram_embedding.safetensors."""
    if isinstance(ngram_bits, bool) or not (1 <= int(ngram_bits) <= 8):
        raise ValueError(f"ngram_bits must be an integer in [1, 8], got {ngram_bits!r}")
    nb = int(ngram_bits)
    os.makedirs(out_dir, exist_ok=True)
    out_path = Path(out_dir) / "ngram_embedding.safetensors"
    prefix = _expected_ngram_prefix_from_config(hf_dir)
    if not force and _ngram_file_ok(out_path, prefix, expected_bits=nb):
        log(
            f"reusing existing {nb}-bit n-gram sidecar {out_path} "
            f"({out_path.stat().st_size / 1e9:.2f} GB)"
        )
        return str(out_path)

    _require_exllamav3_floor()
    from exllamav3 import Config, Model
    from exllamav3.conversion import ngram as ngram_mod
    from exllamav3.modules.ngram_embedding import NGramEmbedding

    if not Path(hf_dir).is_dir():
        raise FileNotFoundError(f"hf_dir does not exist: {hf_dir}")
    t0 = time.time()
    config = Config.from_directory(hf_dir)
    model = Model.from_config(config)
    ngram_modules = []
    for mod in model.modules:
        for m in mod:
            if isinstance(m, NGramEmbedding):
                ngram_modules.append(m)
    if not ngram_modules:
        raise RuntimeError(f"no NGramEmbedding module found in {hf_dir}")
    discovered_prefix = ngram_modules[0].key
    if out_path.exists() and (
        force or not _ngram_file_ok(out_path, discovered_prefix, expected_bits=nb)
    ):
        out_path.unlink()
    eff_cs_search = int(cs_search) if cs_search is not None else (5 if nb <= 6 else 1)
    if eff_cs_search < 1:
        raise ValueError(f"cs_search must be >= 1, got {eff_cs_search}")
    log(
        f"quantizing PLE n-gram table {[m.key for m in ngram_modules]} at K={nb} "
        f"(cs_search={eff_cs_search}) -> {out_path}"
    )
    if hasattr(ngram_mod, "quantize_ngram_tables") and hasattr(ngram_mod, "ngram_source_for"):
        sources = [ngram_mod.ngram_source_for(m, config.stc) for m in ngram_modules]
        ngram_mod.quantize_ngram_tables(
            sources,
            out_path=str(out_path),
            K=nb,
            devices=[int(device)],
            cs_search=eff_cs_search,
            resume=True,
        )
    else:
        args = {
            "out_dir": out_dir,
            "ngram_bits": nb,
            "ngram_file": None,
            "devices": str(int(device)),
            "bits": 2.5,
            "cs_search": eff_cs_search,
        }
        ngram_mod.prepare_ngram_table_for_conversion(args, config, model)
    if not _ngram_file_ok(out_path, discovered_prefix, expected_bits=nb):
        raise RuntimeError(
            f"n-gram quantization did not produce expected K={nb} table ({discovered_prefix}) at {out_path}"
        )
    log(f"n-gram sidecar ready: {out_path.stat().st_size / 1e9:.2f} GB in {time.time() - t0:.0f}s")
    return str(out_path)


def _store_hessians_for_module(
    store_dir: Path, step: int, module, capture_H: dict, linear_keys: list[str]
) -> dict | None:
    import torch
    from exllamav3.modules import Linear

    linears = [m for m in module if isinstance(m, Linear) and m.qmap and m.qmap in capture_H]
    if not linears:
        return None
    qmaps = {}
    lin_to_qmap: dict[str, str] = {}
    for lin in linears:
        qm = lin.qmap
        lin_to_qmap[lin.key] = qm
        if qm in qmaps:
            continue
        hd = capture_H[qm]
        h = hd["H"]
        inf_nan = hd.get("inf_nan")
        if h is None:
            raise RuntimeError(f"{module.key}: missing Hessian tensor for qmap {qm}")
        if h.is_meta:
            raise RuntimeError(f"{module.key}: meta Hessian for qmap {qm}")
        if inf_nan is not None and int(inf_nan[0].item()) + int(inf_nan[1].item()) > 0:
            raise RuntimeError(
                f"{module.key}: non-finite values in Hessian qmap={qm} ({inf_nan.tolist()})"
            )
        if hd.get("packed", False):
            qmaps[qm] = {
                "H_packed": h.detach().float().cpu().contiguous(),
                "n": int(hd["n"]),
                "count": int(hd.get("count", 0)),
                "first_key": str(hd.get("first_key", "")),
                "packed": True,
            }
        else:
            qmaps[qm] = {
                "H": h.detach().float().cpu().contiguous(),
                "n": int(hd["n"]),
                "count": int(hd.get("count", 0)),
                "first_key": str(hd.get("first_key", "")),
                "packed": False,
            }
        if (
            not torch.isfinite(qmaps[qm]["H_packed" if hd.get("packed", False) else "H"])
            .all()
            .item()
        ):
            raise RuntimeError(f"{module.key}: non-finite Hessian qmap={qm}")
    fname = f"hess_{step:03d}.pt"
    payload = {
        "step": int(step),
        "module_key": module.key,
        "qmaps": qmaps,
        "linear_to_qmap": lin_to_qmap,
        "n_linears": len(linears),
    }
    atomic_torch_save(payload, store_dir / fname)
    return {
        "step": int(step),
        "file": fname,
        "module_key": module.key,
        "n_qmaps": len(qmaps),
        "n_linears": len(linears),
        "linear_to_qmap": lin_to_qmap,
        "n_params": sum(linear_keys.get(k, 0) for k in lin_to_qmap),
    }


def capture_clean_hessians(
    hf_dir: str,
    out_dir: str,
    store_dir: str,
    cal_rows: int = 64,
    cal_cols: int = 2048,
    seed: int = 1234,
    device: int = 0,
    max_modules: int | None = None,
    ngram_bits: int = 8,
) -> dict:
    """Deterministic clean teacher-forced Hessian capture for Qwen4 (ExLlamaV3 >= v1.7.6)."""
    import torch

    _require_exllamav3_floor()
    from exllamav3 import Config, Model, Tokenizer
    from exllamav3.conversion import convert_model as cm
    from exllamav3.conversion.calibration_data import get_default_calibration
    from exllamav3.modules import Linear
    from exllamav3.util.memory import malloc_trim

    from . import calibrate

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(store_dir, exist_ok=True)
    if int(cal_cols) <= 0 or int(cal_cols) % 256 != 0:
        raise ValueError(
            f"Qwen4 calibration cal_cols must be a positive multiple of 256 (e.g. 2048 or 4096), got {cal_cols}"
        )
    lock = calibrate.set_deterministic(seed)
    ngram_path = prepare_ngram_file(hf_dir, out_dir, ngram_bits=ngram_bits, device=device)
    # Remove any prior manifest/hess_*.pt from an aborted generation before writing fresh files.
    store_p = Path(store_dir)
    for stale_h in store_p.glob("hess_*.pt"):
        stale_h.unlink()
    stale_manifest = store_p / "manifest.json"
    if stale_manifest.exists():
        stale_manifest.unlink()
    t0 = time.time()

    with qwen4_ple_quant_patch():
        config = Config.from_directory(hf_dir)
        config.infer_params.packed_fp16_source = True
        config.infer_params.ngram_stream_from_disk = False  # hold 20.8 GB sidecar in host RAM
        config.stc.add_tensor_files(ngram_path, warn_if_override=False)
        model = Model.from_config(config)
        log(
            f"architecture={config.architecture} modules={len(model.modules)} "
            f"calibration_all_experts={getattr(model, 'calibration_all_experts', False)}"
        )
        tokenizer = Tokenizer.from_config(config)
        cal_args = {"cal_rows": int(cal_rows), "cal_cols": int(cal_cols)}
        rows = get_default_calibration(cal_args, tokenizer)
        if len(rows) != int(cal_rows):
            raise RuntimeError(f"calibration produced {len(rows)} rows, expected {cal_rows}")
        for r in rows:
            if tuple(r.shape) != (1, int(cal_cols)):
                raise RuntimeError(f"bad calibration row shape {tuple(r.shape)}")
        cal_data_path = Path(store_dir) / "cal_data.safetensors"
        cal_ids = torch.cat([r.long().cpu() for r in rows], dim=0).contiguous()
        atomic_save_file({"input_ids": cal_ids}, cal_data_path)
        cal_sha = hashlib.sha256(cal_ids.numpy().tobytes()).hexdigest()
        log(
            f"calibration rows={len(rows)} cols={cal_cols} tokens={cal_ids.numel()} sha256={cal_sha[:16]}"
        )

        schedule = model.conversion_schedule()
        if max_modules is not None:
            schedule = schedule[: int(max_modules)]
        modes = sorted({m for _i, _inst, m in schedule})
        if any(m != "full" for m in modes):
            raise RuntimeError(f"unexpected Qwen4 conversion schedule modes: {modes}")
        # Parameter counts for manifest/logging.
        param_map: dict[str, int] = {}
        for mod in model.modules:
            for m in mod:
                if isinstance(m, Linear):
                    param_map[m.key] = int(m.in_features) * int(m.out_features)

        state = [r.long().cpu().contiguous() for r in rows]
        original_ids = [r.long().cpu().contiguous() for r in rows]
        preserve: list[dict] = [{} for _ in rows]
        manifest = {
            "hf_dir": os.path.abspath(hf_dir),
            "out_dir": os.path.abspath(out_dir),
            "hessian_store": os.path.abspath(store_dir),
            "cal_rows": int(cal_rows),
            "cal_cols": int(cal_cols),
            "cal_tokens": int(cal_ids.numel()),
            "calibration_corpus": "exllamav3_default",
            "calibration_overlap_with_heldout_golden": (
                "none: capture uses ExLlamaV3 default calibration corpus; held-out golden uses "
                "wt2_eval.txt/code_eval.txt slices"
            ),
            "cal_data": str(cal_data_path),
            "cal_data_sha256": cal_sha,
            "seed": int(seed),
            "deterministic": lock,
            "ngram_bits": int(ngram_bits),
            "ngram_file": os.path.abspath(ngram_path),
            "moe_calibration": (
                "unweighted per-expert H_in; all-expert calibration (gate/up shared H per layer "
                "is identical across experts; down H is per expert); no g^2 routing weighting; "
                "clean teacher-forced unquantized hidden states (never quantized X_q)"
            ),
            "modules": [],
            "linear_map": {},
        }
        for step, (idx, instance, _mode) in enumerate(schedule):
            module = model.modules[idx]
            if instance:
                raise RuntimeError(
                    f"repeated layer instance {instance} not supported for {module.key}"
                )
            t_mod = time.time()
            load_dev = (
                torch.device("cpu")
                if module.caps.get("prefer_cpu")
                else torch.device(f"cuda:{device}")
            )
            log(f"[{step + 1}/{len(schedule)}] {module.key} capture+advance unquantized")
            defer = module.can_defer_load()
            if defer:
                config.stc.begin_deferred_load()
            try:
                module.load(load_dev, keep_source_weights=True)
            finally:
                if defer:
                    config.stc.end_deferred_load()
            try:
                qmaps = module.get_qmaps()
                # PLELayer takes a fused FP16 fast path that bypasses Linear.forward; force the
                # reference op-by-op path during capture so key/value projection Hessians are
                # recorded (qmap-patched PLE projections are part of the DP recipe).
                if hasattr(module, "key_proj") and module.key_proj is not None:
                    module.key_proj.quant_type = None
                if hasattr(module, "value_proj") and module.value_proj is not None:
                    module.value_proj.quant_type = None
                save_rec = None
                if qmaps:
                    capture_H: dict = {}
                    capture_sens: dict = {}
                    all_experts = bool(getattr(model, "calibration_all_experts", False))
                    for ri in range(len(state)):
                        params = {
                            "attn_mode": "flash_attn_nc",
                            "capture": capture_H,
                            "capture_sens": capture_sens,
                            "activate_all_experts": all_experts,
                            "capture_only": all_experts,
                            "input_ids": original_ids[ri],
                            "quant_preserve": dict(preserve[ri]),
                        }
                        x = module.prepare_for_device(state[ri], params)
                        if isinstance(module, Linear) and module.key == "lm_head":
                            # Capture only the input Hessian; do not materialize [T, 248320] logits.
                            module.capture_H(x, params)
                        else:
                            y = module.forward(x, params)
                            del y
                        # Leave preserve untouched here: this is the capture_only forward pass;
                        # the clean unquantized advance pass below owns preserve updates.
                        del x
                    save_rec = _store_hessians_for_module(
                        Path(store_dir),
                        step,
                        module,
                        capture_H,
                        param_map,
                    )
                    if save_rec is not None:
                        manifest["modules"].append(save_rec)
                        manifest["linear_map"].update(save_rec["linear_to_qmap"])
                    del capture_H, capture_sens

                # Clean teacher-forced state advance through the UNQUANTIZED module.
                if not (isinstance(module, Linear) and module.key == "lm_head"):
                    for ri in range(len(state)):
                        params = {
                            "attn_mode": "flash_attn_nc",
                            "input_ids": original_ids[ri],
                            "quant_preserve": dict(preserve[ri]),
                        }
                        x = module.prepare_for_device(state[ri], params)
                        y = module.forward(x, params)
                        state[ri] = cm.store_state(y, state[ri])
                        preserve[ri] = params.get("quant_preserve", preserve[ri])
                        del y, x
                else:
                    # lm_head is last; state advance unnecessary on truncated runs.
                    pass
            finally:
                module.unload()
                config.stc.close()
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                malloc_trim()
            log(
                f"done {module.key} in {time.time() - t_mod:.1f}s "
                f"(qmaps={len(qmaps) if qmaps else 0})"
            )

        manifest["elapsed_sec"] = round(time.time() - t0, 1)
        manifest["n_steps"] = len(schedule)
        # Save per-key files? No: linear_map points into per-module files; loader caches one file.
        manifest_path = Path(store_dir) / "manifest.json"
        atomic_write_text(manifest_path, json.dumps(manifest, indent=1))
        log(
            f"wrote {manifest_path}: {len(manifest['linear_map'])} linear keys, "
            f"{len(manifest['modules'])} Hessian files, {manifest['elapsed_sec']}s"
        )
    return manifest


class Qwen4CleanHessianLoader:
    """Serve precomputed clean Hessians to ExLlamaV3 convert_model.get_H_data."""

    def __init__(self, store_dir: str | Path, orig_get_H_data):
        self.store_dir = Path(store_dir)
        self.orig_get_H_data = orig_get_H_data
        self.manifest = json.loads((self.store_dir / "manifest.json").read_text(encoding="utf-8"))
        self.linear_map: dict[str, str] = dict(self.manifest["linear_map"])
        self.file_for_key: dict[str, str] = {}
        for rec in self.manifest["modules"]:
            for key in rec["linear_to_qmap"]:
                self.file_for_key[key] = rec["file"]
        self._loaded_file: str | None = None
        self._loaded_qmaps: dict[str, dict] = {}
        self._hd_cache: dict[str, dict] = {}
        self.stats = {"calls": 0, "file_loads": 0, "cache_hits": 0}

    @staticmethod
    def _unpack(packed, n: int):
        import torch

        # ExLlamaV3 v1.7.6 hessian_packed layout: block-packed upper triangle of 64x64 blocks.
        B = 64
        nb = -(-int(n) // B)
        expected = (nb * (nb + 1) // 2) * B * B
        if int(packed.numel()) != expected:
            raise ValueError(
                f"packed Hessian size {int(packed.numel())} != expected {expected} for n={n} "
                f"(ExLlamaV3 block-packed layout)"
            )
        blocks = packed.reshape(-1, B, B)
        full = torch.empty((nb * B, nb * B), dtype=packed.dtype, device=packed.device)
        fv = full.view(nb, B, nb, B)
        start = 0
        for bi in range(nb):
            row = blocks[start : start + nb - bi]
            fv[bi, :, bi:, :] = row.permute(1, 0, 2)
            if bi + 1 < nb:
                fv[bi + 1 :, :, bi, :] = row[1:].transpose(1, 2)
            start += nb - bi
        return full if nb * B == n else full[:n, :n].contiguous()

    def _ensure_file(self, fname: str) -> None:
        import torch

        if self._loaded_file == fname:
            return
        self._loaded_file = fname
        self._loaded_qmaps = {}
        self._hd_cache = {}
        payload = torch.load(str(self.store_dir / fname), map_location="cpu", weights_only=True)
        self._loaded_qmaps = payload["qmaps"]
        self.stats["file_loads"] += 1
        # Free previous module Hessians promptly.
        gc.collect()

    def _get_full_H(self, fname: str, qmap: str):
        was_loaded = self._loaded_file == fname and qmap in self._loaded_qmaps
        self._ensure_file(fname)
        rec = self._loaded_qmaps[qmap]
        if rec.get("packed", True):
            return self._unpack(rec["H_packed"], int(rec["n"])), was_loaded
        return rec["H"].float().clone(), was_loaded

    def get_H_data(self, args, linear, capture_H, state):
        self.stats["calls"] += 1
        key = linear.key
        if key.startswith(("mtp.", "model.visual.", "visual.")):
            return self.orig_get_H_data(args, linear, capture_H, state)
        if key not in self.linear_map:
            raise KeyError(
                f"clean Hessian store lacks linear {key!r} "
                f"({len(self.linear_map)} keys in manifest)"
            )
        if state is not None:
            raise RuntimeError(
                "Qwen4CleanHessianLoader requires precomputed-Hessian mode (state=None)"
            )
        fname = self.file_for_key[key]
        qmap = self.linear_map[key]
        # Return an isolated hd dict with a cloned H tensor per linear (matching calibrate.py:273)
        # while keeping raw CPU qmap data cached in _loaded_qmaps (zero extra disk loads). This
        # prevents cross-contamination when ExLlamaV3 mutates H in place under --scaled_hessian.
        H, cache_hit = self._get_full_H(fname, qmap)
        if cache_hit:
            self.stats["cache_hits"] += 1
        if H.shape != (linear.in_features, linear.in_features):
            raise ValueError(
                f"{key}: Hessian shape {tuple(H.shape)} != in_features={linear.in_features}"
            )
        rec = self._loaded_qmaps[qmap]
        count = max(int(rec.get("count", 1)), 1)
        hd = linear.init_H_data(False)
        hd.update(
            {
                "H": H,
                "H_swap_device": linear.device,
                "packed": False,
                "n": int(linear.in_features),
                "first_key": key,
                "count": count,
                "num_total": count,
                "device": linear.device,
                "finalized": False,
            }
        )
        return hd, None


def loader_manifest(store_dir: str | Path) -> dict:
    return json.loads((Path(store_dir) / "manifest.json").read_text(encoding="utf-8"))


def make_probe_dir(dir_: str) -> str:
    """Probe dir with one fake hin file so convert_model selects precomputed-Hessian mode."""
    import torch

    probe_dir = os.path.join(dir_, "hessian_probe")
    os.makedirs(probe_dir, exist_ok=True)
    probe = os.path.join(probe_dir, "model.language_model.layers.0.input.safetensors")
    if not os.path.exists(probe):
        atomic_save_file({"hin": torch.zeros(1, dtype=torch.float32)}, probe)
    return probe_dir


def build_convert_qwen4_argv(
    hf_dir: str,
    out_dir: str,
    work_dir: str,
    recipe: str,
    bits: float,
    *,
    hessian_mode: str = "precomputed",
    hessian_store: str | None = None,
    probe_dir: str | None = None,
    cal_data: str | None = None,
    hout_dir: str | None = None,
    out_scales: str | None = None,
    moe_affinity_eps: float | None = None,
    head_bits: float = 6.0,
    mtp_bits: float = 5.0,
    embed_bits: float = 16.0,
    vision_bits: float = 6.0,
    ngram_bits: int = 8,
    ngram_path: str | None = None,
    codebook: str = "mul1",
    device: int = 0,
    shard_size_mb: int = 4096,
    cal_rows: int = 8,
    cal_cols: int = 2048,
    max_module: int | None = None,
    allow_below_floor: bool = False,
) -> list[str]:
    """Build ExLlamaV3 ``convert_model`` argv for precomputed or online Stage-1 Qwen4 conversion."""
    validate_qwen4_convert_args(
        bits,
        head_bits,
        mtp_bits,
        embed_bits,
        vision_bits,
        ngram_bits,
        codebook,
        allow_below_floor=allow_below_floor,
    )
    if hessian_mode not in ("precomputed", "online"):
        raise ValueError(f"hessian_mode must be 'precomputed' or 'online', got {hessian_mode!r}")
    if moe_affinity_eps is not None:
        if isinstance(moe_affinity_eps, bool):
            raise ValueError(f"moe_affinity_eps must be finite >= 0.0, got {moe_affinity_eps!r}")
        mae = float(moe_affinity_eps)
        if not math.isfinite(mae) or mae < 0.0:
            raise ValueError(f"moe_affinity_eps must be finite >= 0.0, got {moe_affinity_eps!r}")
    if out_scales is not None and (not isinstance(out_scales, str) or not out_scales.strip()):
        raise ValueError(f"out_scales must be a non-empty string, got {out_scales!r}")

    argv = [
        "-i",
        str(hf_dir),
        "-w",
        str(work_dir),
        "-o",
        str(out_dir),
        "-b",
        str(bits),
        "-hb",
        str(head_bits),
        "-mb",
        str(mtp_bits),
        "-eb",
        str(int(embed_bits)),
        "-vb",
        str(int(vision_bits)),
        "-ngb",
        str(int(ngram_bits)),
    ]
    if ngram_path is not None:
        argv += ["-ngf", str(ngram_path)]
    argv += [
        "-cb",
        codebook,
        "-d",
        str(int(device)),
        "-rcp",
        str(recipe),
    ]

    if hessian_mode == "precomputed":
        if moe_affinity_eps is not None and float(moe_affinity_eps) > 0.0:
            raise ValueError(
                "ExLlamaV3 silently disables -mae (moe_affinity_eps) in precomputed Hessian mode "
                "when state=None (convert_model.py:1705); use hessian_mode='online' with "
                "cal_data and optional hout_dir (no 'hin' files) instead"
            )
        if out_scales is not None and out_scales.strip().lower() == "yaqa" and hout_dir is None:
            raise ValueError(
                "--out_scales yaqa is not supported in precomputed mode against a probe dir "
                "(no hout_diag files present -> silent auto fallback); use hessian_mode='online' "
                "with a validated --hout-dir"
            )
        eff_hess = probe_dir or hessian_store
        if not eff_hess:
            raise ValueError("hessian_mode='precomputed' requires hessian_store or probe_dir")
        argv += [
            "-hess",
            str(eff_hess),
            "-cr",
            str(cal_rows),
            "-cc",
            str(cal_cols),
        ]
        if out_scales is not None:
            argv += ["--out_scales", out_scales.strip()]
    else:
        if not cal_data:
            raise ValueError("hessian_mode='online' requires cal_data (-cd)")
        if out_scales is not None and out_scales.strip().lower() == "yaqa" and hout_dir is None:
            raise ValueError("hessian_mode='online' with --out_scales yaqa requires --hout-dir")
        argv += ["-cd", str(cal_data)]
        if cal_rows is not None:
            argv += ["-cr", str(int(cal_rows))]
        if cal_cols is not None:
            argv += ["-cc", str(int(cal_cols))]
        if hout_dir is not None:
            argv += ["--hessians", str(hout_dir)]
        if out_scales is not None:
            argv += ["--out_scales", out_scales.strip()]
        if moe_affinity_eps is not None:
            argv += ["-mae", str(moe_affinity_eps)]

    argv += ["-ss", str(int(shard_size_mb))]
    if max_module is not None:
        argv += ["--max_module", str(int(max_module))]
    return argv


def convert_qwen4(
    hf_dir: str,
    out_dir: str,
    work_dir: str,
    recipe: str,
    hessian_store: str | None = None,
    bits: float = 2.5,
    head_bits: float = 6.0,
    mtp_bits: float = 5.0,
    embed_bits: float = 16.0,
    vision_bits: float = 6.0,
    ngram_bits: int = 8,
    codebook: str = "mul1",
    device: int = 0,
    resident_cap_gb: float = 12.0,
    shard_size_mb: int = 4096,
    out_json: str | None = None,
    max_module: int | None = None,
    allow_below_floor: bool = False,
    cs_search: int | None = None,
    *,
    hessian_mode: str = "precomputed",
    cal_data: str | None = None,
    cal_rows: int | None = None,
    cal_cols: int | None = None,
    hout_dir: str | None = None,
    out_scales: str | None = None,
    moe_affinity_eps: float | None = None,
) -> dict:
    import torch

    _require_exllamav3_floor()
    from exllamav3.conversion import convert_model as cm

    from . import calibrate, hout_diag

    validate_qwen4_convert_args(
        bits,
        head_bits,
        mtp_bits,
        embed_bits,
        vision_bits,
        ngram_bits,
        codebook,
        allow_below_floor=allow_below_floor,
    )
    if not math.isfinite(float(resident_cap_gb)) or float(resident_cap_gb) <= 0.0:
        raise ValueError(f"invalid resident_cap_gb: {resident_cap_gb}")
    if hessian_mode not in ("precomputed", "online"):
        raise ValueError(f"hessian_mode must be 'precomputed' or 'online', got {hessian_mode!r}")
    if hessian_mode == "precomputed":
        if moe_affinity_eps is not None and float(moe_affinity_eps) > 0.0:
            raise ValueError(
                "ExLlamaV3 silently disables -mae (moe_affinity_eps) in precomputed Hessian mode "
                "when state=None (convert_model.py:1705); use hessian_mode='online' instead"
            )
        if out_scales is not None and out_scales.strip().lower() == "yaqa":
            raise ValueError(
                "--out_scales yaqa is not supported in hessian_mode='precomputed' "
                "(precomputed probe_dir uses synthetic hin stubs); use hessian_mode='online' with --hout-dir"
            )
        if not hessian_store:
            raise ValueError("hessian_mode='precomputed' requires hessian_store")
    else:
        if not cal_data or not Path(cal_data).is_file():
            raise FileNotFoundError(
                f"hessian_mode='online' requires existing cal_data: {cal_data!r}"
            )
        if hout_dir is not None:
            hout_diag.validate_hout_dir(hout_dir)
        elif out_scales is not None and out_scales.strip().lower() == "yaqa":
            raise ValueError("hessian_mode='online' with --out_scales yaqa requires --hout-dir")

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(work_dir, exist_ok=True)
    # Reject stale output checkpoints but allow a prepared ngram sidecar in out_dir.
    stale = [
        p.name
        for p in Path(out_dir).glob("*.safetensors")
        if p.name != "ngram_embedding.safetensors"
    ]
    if stale:
        raise FileExistsError(f"out_dir already contains model shards: {stale[:5]}")

    eff_cs_search = cs_search if cs_search is not None else (5 if int(ngram_bits) <= 6 else None)
    ngram_path = prepare_ngram_file(
        hf_dir, out_dir, ngram_bits=ngram_bits, device=device, cs_search=eff_cs_search
    )

    probe_root = None
    loader = None
    eff_out_scales = out_scales
    eff_mae = moe_affinity_eps
    if hessian_mode == "precomputed":
        assert_store = str(hessian_store)
        cal_data_path = Path(assert_store) / "cal_data.safetensors"
        probe_root = tempfile.mkdtemp(prefix="hybrid_ptq_q4probe_", dir=work_dir)
        probe_dir = make_probe_dir(probe_root)
        manifest = loader_manifest(assert_store)
        cal_rows = int(manifest.get("cal_rows", 8))
        cal_cols = int(manifest.get("cal_cols", 2048))
        argv = build_convert_qwen4_argv(
            hf_dir,
            out_dir,
            work_dir,
            recipe,
            bits,
            hessian_mode="precomputed",
            hessian_store=assert_store,
            probe_dir=probe_dir,
            out_scales=eff_out_scales,
            moe_affinity_eps=eff_mae,
            head_bits=head_bits,
            mtp_bits=mtp_bits,
            embed_bits=embed_bits,
            vision_bits=vision_bits,
            ngram_bits=ngram_bits,
            ngram_path=ngram_path,
            codebook=codebook,
            device=device,
            shard_size_mb=shard_size_mb,
            cal_rows=cal_rows,
            cal_cols=cal_cols,
            max_module=max_module,
            allow_below_floor=allow_below_floor,
        )
        loader = Qwen4CleanHessianLoader(assert_store, cm.get_H_data)
        if cal_data_path.exists():
            log(f"using precomputed clean Hessians; cal_data={cal_data_path}")
    else:
        if eff_out_scales is None and hout_dir is not None:
            eff_out_scales = "yaqa"
        if eff_mae is None:
            eff_mae = 0.05
        eff_cal_rows = cal_rows
        eff_cal_cols = cal_cols
        if (eff_cal_rows is None or eff_cal_cols is None) and cal_data and Path(cal_data).is_file():
            from safetensors import safe_open

            with safe_open(str(cal_data), framework="pt", device="cpu") as sf:
                key = "input_ids" if "input_ids" in sf.keys() else next(iter(sf.keys()), None)
                if key is not None:
                    shp = sf.get_slice(key).get_shape()
                    if len(shp) == 2:
                        if eff_cal_rows is None:
                            eff_cal_rows = int(shp[0])
                        if eff_cal_cols is None:
                            eff_cal_cols = int(shp[1])
        argv = build_convert_qwen4_argv(
            hf_dir,
            out_dir,
            work_dir,
            recipe,
            bits,
            hessian_mode="online",
            cal_data=cal_data,
            hout_dir=hout_dir,
            out_scales=eff_out_scales,
            moe_affinity_eps=eff_mae,
            head_bits=head_bits,
            mtp_bits=mtp_bits,
            embed_bits=embed_bits,
            vision_bits=vision_bits,
            ngram_bits=ngram_bits,
            ngram_path=ngram_path,
            codebook=codebook,
            device=device,
            shard_size_mb=shard_size_mb,
            cal_rows=eff_cal_rows,
            cal_cols=eff_cal_cols,
            max_module=max_module,
            allow_below_floor=allow_below_floor,
        )

    lock = calibrate.set_deterministic(1234)
    args = cm.parser.parse_args(argv)
    orig_get_h = cm.get_H_data
    t0 = time.time()
    log(
        f"starting stock EXL3 Qwen4 conversion ({hessian_mode}): bits={bits} head={head_bits} "
        f"mtp={mtp_bits} embed={embed_bits} vision={vision_bits} ngram={ngram_bits} "
        f"out_scales={eff_out_scales} mae={eff_mae} recipe={recipe}"
    )
    prev_grad = torch.is_grad_enabled()
    torch.set_grad_enabled(False)
    try:
        with qwen4_ple_quant_patch():
            if loader is not None:
                cm.get_H_data = loader.get_H_data
            in_args, job_state, ok, err = cm.prepare(args)
            if not ok:
                raise RuntimeError(f"convert_model.prepare failed: {err}")
            try:
                cm.main(in_args, job_state)
            except SystemExit as exc:
                if max_module is not None and exc.code in (None, 0):
                    log(f"convert_model stopped cleanly at --max_module {max_module}")
                else:
                    raise
    finally:
        torch.set_grad_enabled(prev_grad)
        if loader is not None:
            cm.get_H_data = orig_get_h
        if probe_root is not None:
            safe_rmtree(probe_root, ignore_errors=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    elapsed = round(time.time() - t0, 1)
    acct = analyze_exl3(out_dir)
    res = {
        "out_dir": os.path.abspath(out_dir),
        "hf_dir": os.path.abspath(hf_dir),
        "hessian_mode": hessian_mode,
        "argv": argv,
        "bits": float(bits),
        "head_bits": float(head_bits),
        "embed_bits": float(embed_bits),
        "mtp_bits": float(mtp_bits),
        "vision_bits": float(vision_bits),
        "ngram_bits": int(ngram_bits),
        "cs_search": eff_cs_search,
        "out_scales": eff_out_scales,
        "moe_affinity_eps": eff_mae,
        "cal_data": os.path.abspath(cal_data) if cal_data else None,
        "hout_dir": os.path.abspath(hout_dir) if hout_dir else None,
        "codebook": codebook,
        "hessian_store": os.path.abspath(hessian_store) if hessian_store else None,
        "hessian_stats": loader.stats if loader is not None else None,
        "deterministic": lock,
        "accounting": acct,
        "resident_cap_gb": float(resident_cap_gb),
        "resident_cap_ok": bool(
            acct["resident_gb_excl_mtp_host_embed"] <= float(resident_cap_gb) + 1e-9
        ),
        "sec": elapsed,
    }
    if out_json:
        atomic_write_text(out_json, json.dumps(res, indent=1))
    log(
        f"conversion done in {elapsed}s; resident={acct['resident_gb_excl_mtp_host_embed']} GB "
        f"(cap {resident_cap_gb}); ngram_excluded={acct['ngram_sidecar_gb_excluded']} GB"
    )
    if not res["resident_cap_ok"]:
        raise RuntimeError(
            f"resident_gb {acct['resident_gb_excl_mtp_host_embed']} > cap {resident_cap_gb}"
        )
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Qwen4-35B-A3B clean calibration + stock EXL3 pipeline"
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("prepare-ngram")
    p1.add_argument("--hf-dir", required=True)
    p1.add_argument("--out-dir", required=True)
    p1.add_argument("--ngram-bits", type=int, default=8)
    p1.add_argument("--cs-search", type=int, default=None)
    p1.add_argument("--device", type=int, default=0)
    p1.add_argument("--force", action="store_true")

    p2 = sub.add_parser("capture-hessians")
    p2.add_argument("--hf-dir", required=True)
    p2.add_argument("--out-dir", required=True)
    p2.add_argument("--hessian-dir", required=True)
    p2.add_argument("--cal-rows", type=int, default=64)
    p2.add_argument("--cal-cols", type=int, default=2048)
    p2.add_argument("--seed", type=int, default=1234)
    p2.add_argument("--device", type=int, default=0)
    p2.add_argument("--max-modules", type=int, default=None)
    p2.add_argument("--ngram-bits", type=int, default=8)
    p2.add_argument("--out-json", default=None)

    p3 = sub.add_parser("convert")
    p3.add_argument("--hf-dir", required=True)
    p3.add_argument("--out-dir", required=True)
    p3.add_argument("--work-dir", required=True)
    p3.add_argument("--recipe", required=True)
    p3.add_argument("--hessian-dir", default=None)
    p3.add_argument(
        "--hessian-mode",
        choices=("precomputed", "online"),
        default="precomputed",
        help="precomputed clean teacher Hessians (default) or Stage-1 online quantized-stream",
    )
    p3.add_argument("--cal-data", default=None, help="cal_data.safetensors (-cd) for online mode")
    p3.add_argument(
        "--hout-dir", default=None, help="validated hout_diag dir (--hessians, no 'hin' keys)"
    )
    p3.add_argument("--out-scales", default=None, help="ExLlamaV3 --out_scales (e.g. yaqa or auto)")
    p3.add_argument(
        "--moe-affinity-eps",
        type=float,
        default=None,
        help="ExLlamaV3 -mae MoE affinity epsilon (online mode only)",
    )
    p3.add_argument("--bits", type=float, required=True)
    p3.add_argument("--head-bits", type=float, default=6.0)
    p3.add_argument("--mtp-bits", type=float, default=5.0)
    p3.add_argument("--embed-bits", type=float, default=16.0)
    p3.add_argument("--vision-bits", type=float, default=6.0)
    p3.add_argument("--ngram-bits", type=int, default=8)
    p3.add_argument("--cs-search", type=int, default=None)
    p3.add_argument("--allow-below-floor", action="store_true", default=False)
    p3.add_argument("--codebook", default="mul1")
    p3.add_argument("--device", type=int, default=0)
    p3.add_argument("--resident-cap-gb", type=float, default=12.0)
    p3.add_argument("--shard-size-mb", type=int, default=4096)
    p3.add_argument("--out-json", default=None)
    p3.add_argument("--max-module", type=int, default=None)

    args = ap.parse_args(argv)
    if args.cmd == "prepare-ngram":
        path = prepare_ngram_file(
            args.hf_dir,
            args.out_dir,
            args.ngram_bits,
            args.device,
            force=args.force,
            cs_search=args.cs_search,
        )
        print(json.dumps({"ngram_file": path}, indent=1))
        return 0
    if args.cmd == "capture-hessians":
        res = capture_clean_hessians(
            args.hf_dir,
            args.out_dir,
            args.hessian_dir,
            cal_rows=args.cal_rows,
            cal_cols=args.cal_cols,
            seed=args.seed,
            device=args.device,
            max_modules=args.max_modules,
            ngram_bits=args.ngram_bits,
        )
        if args.out_json:
            atomic_write_text(
                args.out_json,
                json.dumps({k: v for k, v in res.items() if k != "linear_map"}, indent=1),
            )
        print(
            json.dumps(
                {
                    k: res[k]
                    for k in (
                        "cal_rows",
                        "cal_cols",
                        "cal_tokens",
                        "cal_data_sha256",
                        "n_steps",
                        "ngram_bits",
                        "elapsed_sec",
                    )
                    if k in res
                },
                indent=1,
            )
        )
        return 0
    if args.cmd == "convert":
        if args.hessian_mode == "precomputed" and not args.hessian_dir:
            ap.error("--hessian-dir is required for --hessian-mode precomputed")
        if args.hessian_mode == "online" and not args.cal_data:
            ap.error("--cal-data is required for --hessian-mode online")
        res = convert_qwen4(
            args.hf_dir,
            args.out_dir,
            args.work_dir,
            args.recipe,
            args.hessian_dir,
            args.bits,
            args.head_bits,
            args.mtp_bits,
            args.embed_bits,
            args.vision_bits,
            args.ngram_bits,
            args.codebook,
            args.device,
            args.resident_cap_gb,
            args.shard_size_mb,
            args.out_json,
            args.max_module,
            allow_below_floor=bool(args.allow_below_floor),
            cs_search=args.cs_search,
            hessian_mode=args.hessian_mode,
            cal_data=args.cal_data,
            hout_dir=args.hout_dir,
            out_scales=args.out_scales,
            moe_affinity_eps=args.moe_affinity_eps,
        )
        print(
            json.dumps(
                {
                    k: res[k]
                    for k in (
                        "out_dir",
                        "bits",
                        "head_bits",
                        "embed_bits",
                        "mtp_bits",
                        "vision_bits",
                        "ngram_bits",
                        "accounting",
                        "resident_cap_ok",
                        "sec",
                    )
                },
                indent=1,
            )
        )
        return 0 if res.get("resident_cap_ok") else 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
