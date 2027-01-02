"""Stock ExLlamaV3 (>= v1.7.6) EXL3 conversion wrapper with streamed challenge Hessians.

Hard invariants enforced before calling ExLlamaV3:
  * codebook mul1, embed 16-bit host (``-eb 16``), lm_head >= 6-bit (``-hb >= 6``),
    MTP 5-bit floor (``-mb 5``), recipe-driven trunk allocation.
  * challenge Hessians are streamed one shard at a time (1-file FIFO) via calibrate.
  * post-conversion accounting must satisfy ``resident_gb <= resident_cap_gb``.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import tempfile
import time
from pathlib import Path

from . import calibrate, hout_diag
from .atomic_io import atomic_save_file, atomic_write_text, safe_rmtree
from .export_stock import analyze_exl3, get_exllamav3_version

EXPECTED_EXLLAMAV3 = "1.7.6"
RECOMMENDED_EXLLAMAV3 = "1.8.0"
_SEMVER_RE = re.compile(r"^\s*v?(\d+)\.(\d+)(?:\.(\d+))?")


def parse_semver(ver: str | None) -> tuple[int, int, int] | None:
    """Parse leading ``v?MAJOR.MINOR[.PATCH]`` tuple from a version or git-describe string."""
    if not ver:
        return None
    m = _SEMVER_RE.match(str(ver))
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3) or 0))


def check_exllamav3_api(expected: str = EXPECTED_EXLLAMAV3) -> dict:
    """Verify installed ExLlamaV3 version (incl. source checkouts) and conversion API compatibility."""
    import torch

    version = get_exllamav3_version()
    if version is None:
        raise RuntimeError("exllamav3 not importable")
    git_describe = None
    try:
        import shutil
        import subprocess

        import exllamav3

        git_exe = shutil.which("git")
        if git_exe:
            src_dir = Path(exllamav3.__file__).resolve().parents[1]
            git_describe = subprocess.check_output(  # noqa: S603
                [git_exe, "-C", str(src_dir), "describe", "--tags", "--always"],
                text=True,
            ).strip()
    except (OSError, subprocess.SubprocessError, ValueError):
        git_describe = None
    from exllamav3.conversion import convert_model as cm
    from exllamav3.conversion.allocation import create_q_strategy, create_q_strategy_from_recipe
    from exllamav3.modules import Linear

    required = [
        "parser",
        "prepare",
        "main",
        "get_H_data",
        "make_quant_args",
        "get_base_model",
        "save_tensor",
    ]
    missing = [name for name in required if not hasattr(cm, name)]
    if missing:
        raise RuntimeError(f"exllamav3 conversion API missing: {missing}")
    for fn in (create_q_strategy, create_q_strategy_from_recipe, Linear):
        if fn is None:
            raise RuntimeError("exllamav3 conversion allocation/Linear API missing")
    flags = {}
    stage1_flags = {}
    try:
        help_txt = cm.parser.format_help()
        for fl in ("--recipe", "-eb", "-hb", "-mb", "-cb"):
            flags[fl] = fl in help_txt
        for fl in ("--out_scales", "-mae", "--moe_affinity_eps", "-cd", "-ngb"):
            found = fl in help_txt
            flags[fl] = found
            stage1_flags[fl] = found
    except (AttributeError, RuntimeError, ValueError):
        flags = {}
        stage1_flags = {}
    info = {
        "version": version,
        "expected": expected,
        "recommended": RECOMMENDED_EXLLAMAV3,
        "git_describe": git_describe,
        "api_ok": True,
        "flags": flags,
        "stage1_flags": stage1_flags,
        "torch": torch.__version__,
    }
    if expected and version:
        v_cur = parse_semver(version)
        v_min = parse_semver(expected)
        if v_min is not None:
            if v_cur is None or v_cur < v_min:
                info["version_mismatch"] = True
        elif not str(version).lstrip("v").startswith(str(expected)):
            info["version_mismatch"] = True
    return info


def make_probe_dir(dir_: str) -> str:
    """Probe dir containing a tiny 'hin' file so convert_model selects precomputed-Hessian mode."""
    import torch

    probe_dir = os.path.join(dir_, "probe")
    os.makedirs(probe_dir, exist_ok=True)
    probe = os.path.join(probe_dir, "model.language_model.layers.0.input.safetensors")
    if not os.path.exists(probe):
        atomic_save_file({"hin": torch.zeros(1, dtype=torch.float32)}, probe)
    return probe_dir


def validate_invariants(
    head_bits: float,
    embed_bits: float,
    mtp_bits: float | None,
    codebook: str,
    bits: float | None = None,
    vision_bits: float | None = None,
    allow_below_floor: bool = False,
) -> None:
    if codebook != "mul1":
        raise ValueError(f"only stock mul1 codebook allowed, got {codebook!r}")
    hb = float(head_bits)
    eb = float(embed_bits)
    if not math.isfinite(hb) or hb <= 0.0 or (not allow_below_floor and hb < 6.0 - 1e-9):
        raise ValueError(f"lm_head floor violated: -hb {head_bits} < 6")
    if not math.isfinite(eb) or abs(eb - 16.0) > 1e-9:
        raise ValueError(f"embed must be host BF16 (-eb 16), got {embed_bits}")
    if mtp_bits is not None:
        mb = float(mtp_bits)
        if not math.isfinite(mb) or mb < 5.0 - 1e-9:
            raise ValueError(f"MTP floor violated: -mb {mtp_bits} < 5")
    if bits is not None:
        bf = float(bits)
        if not math.isfinite(bf) or bf <= 0.0:
            raise ValueError(f"invalid trunk bits: {bits}")
    if vision_bits is not None:
        vb = float(vision_bits)
        if not math.isfinite(vb) or vb <= 0.0:
            raise ValueError(f"invalid vision bits: {vision_bits}")


def build_convert_argv(
    hf_dir: str,
    work_dir: str,
    out_dir: str,
    bits: float,
    recipe: str | None,
    head_bits: float = 6.0,
    mtp_bits: float | None = 5.0,
    embed_bits: float = 16.0,
    codebook: str = "mul1",
    vision_bits: float | None = None,
    device: int = 0,
    extra: list[str] | None = None,
    allow_below_floor: bool = False,
    *,
    out_scales: str | None = None,
    hout_dir: str | None = None,
    cal_data: str | None = None,
    cal_rows: int | None = None,
    cal_cols: int | None = None,
    moe_affinity_eps: float | None = None,
    ngram_bits: int | None = None,
    precomputed_hessians: bool = False,
) -> list[str]:
    validate_invariants(
        head_bits,
        embed_bits,
        mtp_bits,
        codebook,
        bits=bits,
        vision_bits=vision_bits,
        allow_below_floor=allow_below_floor,
    )
    if moe_affinity_eps is not None:
        if isinstance(moe_affinity_eps, bool):
            raise ValueError(
                f"moe_affinity_eps must be a non-negative float, got {moe_affinity_eps!r}"
            )
        mae = float(moe_affinity_eps)
        if not math.isfinite(mae) or mae < 0.0:
            raise ValueError(f"moe_affinity_eps must be finite >= 0.0, got {moe_affinity_eps!r}")
        if precomputed_hessians and mae > 0.0:
            raise ValueError(
                "ExLlamaV3 silently disables -mae (moe_affinity_eps) when precomputed Hessians "
                "set state=None (convert_model.py:1705); use online_convert() with -cd and "
                "--hessians {hout_dir} (no 'hin' files) instead"
            )
    if out_scales is not None:
        if not isinstance(out_scales, str) or not out_scales.strip():
            raise ValueError(
                f"out_scales must be a non-empty string (e.g. 'auto' or 'yaqa'), got {out_scales!r}"
            )
    if ngram_bits is not None:
        if isinstance(ngram_bits, bool):
            raise ValueError(f"ngram_bits must be an integer in [1, 8], got {ngram_bits!r}")
        nb = float(ngram_bits)
        if not math.isfinite(nb) or abs(nb - round(nb)) > 1e-9 or not (1 <= int(round(nb)) <= 8):
            raise ValueError(f"ngram_bits must be an integer in [1, 8], got {ngram_bits!r}")
    if precomputed_hessians and extra:
        for i, tok in enumerate(extra):
            t_s = str(tok)
            if t_s in ("-mae", "--moe_affinity_eps") and i + 1 < len(extra):
                if float(extra[i + 1]) > 0.0:
                    raise ValueError(
                        "ExLlamaV3 silently disables -mae in precomputed streamed mode (state=None); "
                        "use online_convert() instead"
                    )
            elif t_s.startswith(("-mae=", "--moe_affinity_eps=")):
                if float(t_s.split("=", 1)[1]) > 0.0:
                    raise ValueError(
                        "ExLlamaV3 silently disables -mae in precomputed streamed mode (state=None); "
                        "use online_convert() instead"
                    )
            elif (
                t_s == "--out_scales" and i + 1 < len(extra) and str(extra[i + 1]).lower() == "yaqa"
            ):
                raise ValueError(
                    "--out_scales yaqa is not supported in precomputed streamed mode (no hout_diag)"
                )
            elif t_s.lower() == "--out_scales=yaqa":
                raise ValueError(
                    "--out_scales yaqa is not supported in precomputed streamed mode (no hout_diag)"
                )
    if out_scales is not None and out_scales.strip().lower() == "yaqa":
        if precomputed_hessians or hout_dir is None:
            raise ValueError("--out_scales yaqa requires online mode with a validated --hout-dir")
    if extra and any(tok == "-mar" or str(tok).startswith("-mar=") for tok in extra):
        raise ValueError(
            "nonexistent flag '-mar' is forbidden; use moe_affinity_eps ('-mae') instead"
        )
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
    ]
    if mtp_bits is not None:
        argv += ["-mb", str(mtp_bits)]
    argv += [
        "-eb",
        str(int(embed_bits)),
        "-cb",
        codebook,
        "-d",
        str(int(device)),
    ]
    if recipe:
        argv += ["--recipe", str(recipe)]
    if vision_bits is not None:
        argv += ["--vision_bits", str(vision_bits)]
    if out_scales is not None:
        argv += ["--out_scales", out_scales.strip()]
    if hout_dir is not None:
        argv += ["--hessians", str(hout_dir)]
    if cal_data is not None:
        argv += ["-cd", str(cal_data)]
    if cal_rows is not None:
        argv += ["-cr", str(int(cal_rows))]
    if cal_cols is not None:
        argv += ["-cc", str(int(cal_cols))]
    if moe_affinity_eps is not None:
        argv += ["-mae", str(moe_affinity_eps)]
    if ngram_bits is not None:
        argv += ["-ngb", str(int(round(float(ngram_bits))))]
    if extra:
        argv += list(extra)
    return argv


def streamed_convert(
    hf_dir: str,
    work_dir: str,
    out_dir: str,
    bits: float,
    recipe: str | None = None,
    head_bits: float = 6.0,
    mtp_bits: float | None = 5.0,
    embed_bits: float = 16.0,
    codebook: str = "mul1",
    stream_repo: str = calibrate.REPO_ID,
    stream_prefix: str = calibrate.PREFIX,
    stream_tmp: str | None = None,
    device: int = 0,
    vision_bits: float | None = None,
    extra: list[str] | None = None,
    resident_cap_gb: float | None = None,
    allow_below_floor: bool = False,
) -> dict:
    """Run ExLlamaV3 convert_model with 1-file FIFO streaming challenge Hessians."""
    import torch
    from exllamav3.conversion import convert_model as cm

    validate_invariants(
        head_bits,
        embed_bits,
        mtp_bits,
        codebook,
        bits=bits,
        vision_bits=vision_bits,
        allow_below_floor=allow_below_floor,
    )
    if resident_cap_gb is not None and (
        not math.isfinite(float(resident_cap_gb)) or float(resident_cap_gb) <= 0.0
    ):
        raise ValueError(f"invalid resident_cap_gb: {resident_cap_gb}")
    os.makedirs(work_dir, exist_ok=True)
    if stream_tmp is None:
        stream_tmp = os.path.join(tempfile.gettempdir(), "hess_stream")
    os.makedirs(os.path.dirname(os.path.abspath(out_dir)), exist_ok=True)
    base_dir = os.path.abspath(os.path.expanduser(stream_tmp))
    os.makedirs(base_dir, exist_ok=True)
    run_tmp = tempfile.mkdtemp(prefix="hybrid_ptq_stream_", dir=base_dir)
    orig_get_h = cm.get_H_data
    t0 = time.time()
    prev_grad = torch.is_grad_enabled()
    torch.set_grad_enabled(False)
    try:
        argv = build_convert_argv(
            hf_dir,
            work_dir,
            out_dir,
            bits,
            recipe,
            head_bits,
            mtp_bits,
            embed_bits,
            codebook,
            vision_bits,
            device,
            extra,
            allow_below_floor=allow_below_floor,
            precomputed_hessians=True,
        )
        args = cm.parser.parse_args(argv)
        args.hessians = make_probe_dir(run_tmp)
        loader = calibrate.StreamingHessianLoader(stream_repo, stream_prefix, run_tmp)
        cm.get_H_data = loader.get_H_data
        in_args, job_state, ok, err = cm.prepare(args)
        if not ok:
            raise RuntimeError(f"convert_model.prepare failed: {err}")
        try:
            cm.main(in_args, job_state)
        finally:
            calibrate.log(
                f"stream done: {loader.n_files} Hessian files, "
                f"{loader.bytes_downloaded / 1e9:.2f} GB, peak layer cache "
                f"{loader.peak_cache_files} files / {loader.peak_cache_bytes / 1e9:.2f} GB",
                "stream-hess",
            )
    finally:
        torch.set_grad_enabled(prev_grad)
        cm.get_H_data = orig_get_h
        if os.path.isdir(run_tmp):
            safe_rmtree(run_tmp, ignore_errors=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    elapsed = round(time.time() - t0, 1)
    acct = analyze_exl3(out_dir)
    res = {
        "out_dir": out_dir,
        "argv": argv,
        "bits": bits,
        "head_bits": head_bits,
        "embed_bits": embed_bits,
        "mtp_bits": mtp_bits,
        "codebook": codebook,
        "stream": {
            "n_files": loader.n_files,
            "bytes_downloaded": loader.bytes_downloaded,
            "peak_cache_files": loader.peak_cache_files,
            "peak_cache_bytes": loader.peak_cache_bytes,
        },
        "accounting": acct,
        "sec": elapsed,
    }
    if resident_cap_gb is not None:
        res["resident_cap_gb"] = float(resident_cap_gb)
        res["resident_cap_ok"] = bool(
            acct["resident_gb_excl_mtp_host_embed"] <= float(resident_cap_gb) + 1e-9
        )
        if not res["resident_cap_ok"]:
            raise RuntimeError(
                f"converted resident_gb {acct['resident_gb_excl_mtp_host_embed']} > cap {resident_cap_gb}"
            )
    return res


def online_convert(
    hf_dir: str,
    work_dir: str,
    out_dir: str,
    bits: float,
    cal_data: str,
    recipe: str | None = None,
    head_bits: float = 6.0,
    mtp_bits: float | None = 5.0,
    embed_bits: float = 16.0,
    codebook: str = "mul1",
    vision_bits: float | None = None,
    device: int = 0,
    extra: list[str] | None = None,
    resident_cap_gb: float | None = None,
    allow_below_floor: bool = False,
    *,
    hout_dir: str | None = None,
    out_scales: str | None = None,
    moe_affinity_eps: float | None = None,
    ngram_bits: int | None = None,
    cal_rows: int | None = None,
    cal_cols: int | None = None,
) -> dict:
    """Run Stage-1 online quantized-stream EXL3 conversion (live ``state``, no ``hin`` probe).

    Defaults ``out_scales`` to ``"yaqa"`` whenever ``hout_dir`` is provided (else ``None`` /
    ExLlamaV3 ``"auto"``) and ``moe_affinity_eps`` to ``0.05`` unless explicitly overridden.
    """
    import torch
    from exllamav3.conversion import convert_model as cm

    validate_invariants(
        head_bits,
        embed_bits,
        mtp_bits,
        codebook,
        bits=bits,
        vision_bits=vision_bits,
        allow_below_floor=allow_below_floor,
    )
    if resident_cap_gb is not None and (
        not math.isfinite(float(resident_cap_gb)) or float(resident_cap_gb) <= 0.0
    ):
        raise ValueError(f"invalid resident_cap_gb: {resident_cap_gb}")
    if not cal_data or not Path(cal_data).is_file():
        raise FileNotFoundError(f"cal_data file does not exist: {cal_data!r}")
    eff_out_scales = "yaqa" if (out_scales is None and hout_dir is not None) else out_scales
    if eff_out_scales is not None and eff_out_scales.strip().lower() == "yaqa" and hout_dir is None:
        raise ValueError("online_convert with out_scales='yaqa' requires a validated hout_dir")
    eff_mae = 0.05 if moe_affinity_eps is None else moe_affinity_eps
    hout_validation = None
    if hout_dir is not None:
        hout_validation = hout_diag.validate_hout_dir(hout_dir)

    argv = build_convert_argv(
        hf_dir,
        work_dir,
        out_dir,
        bits,
        recipe,
        head_bits,
        mtp_bits,
        embed_bits,
        codebook,
        vision_bits,
        device,
        extra,
        allow_below_floor=allow_below_floor,
        out_scales=eff_out_scales,
        hout_dir=hout_dir,
        cal_data=cal_data,
        cal_rows=cal_rows,
        cal_cols=cal_cols,
        moe_affinity_eps=eff_mae,
        ngram_bits=ngram_bits,
        precomputed_hessians=False,
    )
    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_dir)), exist_ok=True)
    t0 = time.time()
    prev_grad = torch.is_grad_enabled()
    torch.set_grad_enabled(False)
    try:
        args = cm.parser.parse_args(argv)
        in_args, job_state, ok, err = cm.prepare(args)
        if not ok:
            raise RuntimeError(f"convert_model.prepare failed: {err}")
        cm.main(in_args, job_state)
    finally:
        torch.set_grad_enabled(prev_grad)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    elapsed = round(time.time() - t0, 1)
    acct = analyze_exl3(out_dir)
    res = {
        "out_dir": out_dir,
        "mode": "online",
        "argv": argv,
        "bits": bits,
        "head_bits": head_bits,
        "embed_bits": embed_bits,
        "mtp_bits": mtp_bits,
        "codebook": codebook,
        "cal_data": str(cal_data),
        "hout_dir": str(hout_dir) if hout_dir is not None else None,
        "hout_validation": hout_validation,
        "out_scales": eff_out_scales,
        "moe_affinity_eps": eff_mae,
        "ngram_bits": ngram_bits,
        "accounting": acct,
        "sec": elapsed,
    }
    if resident_cap_gb is not None:
        res["resident_cap_gb"] = float(resident_cap_gb)
        res["resident_cap_ok"] = bool(
            acct["resident_gb_excl_mtp_host_embed"] <= float(resident_cap_gb) + 1e-9
        )
        if not res["resident_cap_ok"]:
            raise RuntimeError(
                f"converted resident_gb {acct['resident_gb_excl_mtp_host_embed']} > cap {resident_cap_gb}"
            )
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Streamed or online stock EXL3 conversion")
    ap.add_argument("--check-api", action="store_true", help="only verify ExLlamaV3 API/version")
    ap.add_argument("--hf-dir")
    ap.add_argument("--work-dir")
    ap.add_argument("--out-dir")
    ap.add_argument("--bits", type=float, default=2.43)
    ap.add_argument("--recipe", default=None)
    ap.add_argument("--head-bits", type=float, default=6.0)
    ap.add_argument("--mtp-bits", type=float, default=5.0)
    ap.add_argument(
        "--no-mtp",
        action="store_true",
        default=False,
        help="omit -mb for models without built-in MTP layers (e.g. Nemotron Bolt-74B)",
    )
    ap.add_argument("--embed-bits", type=float, default=16.0)
    ap.add_argument("--codebook", default="mul1")
    ap.add_argument("--vision-bits", type=float, default=None)
    ap.add_argument(
        "--allow-below-floor",
        action="store_true",
        default=False,
        help="explicitly allow head_bits < 6.0 for ablations",
    )
    ap.add_argument(
        "--online",
        action="store_true",
        default=False,
        help="use Stage-1 online quantized-stream conversion (live state, -cd, optional hout_dir/-mae)",
    )
    ap.add_argument("--cal-data", default=None, help="calibration dataset path (-cd) for --online")
    ap.add_argument("--cal-rows", type=int, default=None, help="calibration rows (-cr)")
    ap.add_argument(
        "--cal-cols", type=int, default=None, help="calibration columns (-cc, e.g. 4096)"
    )
    ap.add_argument("--hout-dir", default=None, help="validated hout_diag directory (--hessians)")
    ap.add_argument("--out-scales", default=None, help="ExLlamaV3 --out_scales (e.g. yaqa or auto)")
    ap.add_argument(
        "--moe-affinity-eps",
        type=float,
        default=None,
        help="ExLlamaV3 -mae MoE affinity epsilon (online mode only)",
    )
    ap.add_argument("--ngram-bits", type=int, default=None, help="PLE n-gram sidecar bits (-ngb)")
    ap.add_argument("--stream-repo", default=calibrate.REPO_ID)
    ap.add_argument("--stream-prefix", default=calibrate.PREFIX)
    ap.add_argument("--stream-tmp", default=None)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--resident-cap-gb", type=float, default=8.44)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args(argv)
    if args.check_api:
        info = check_exllamav3_api()
        print(json.dumps(info, indent=1))
        return 0 if not info.get("version_mismatch") else 2
    if not (args.hf_dir and args.work_dir and args.out_dir):
        ap.error("--hf-dir --work-dir --out-dir required")
    mtp_bits = None if args.no_mtp else args.mtp_bits
    if args.online:
        if not args.cal_data:
            ap.error("--cal-data is required with --online")
        res = online_convert(
            args.hf_dir,
            args.work_dir,
            args.out_dir,
            args.bits,
            args.cal_data,
            args.recipe,
            args.head_bits,
            mtp_bits,
            args.embed_bits,
            args.codebook,
            args.vision_bits,
            args.device,
            resident_cap_gb=args.resident_cap_gb,
            allow_below_floor=bool(args.allow_below_floor),
            hout_dir=args.hout_dir,
            out_scales=args.out_scales,
            moe_affinity_eps=args.moe_affinity_eps,
            ngram_bits=args.ngram_bits,
            cal_rows=args.cal_rows,
            cal_cols=args.cal_cols,
        )
        print_keys = (
            "out_dir",
            "mode",
            "bits",
            "head_bits",
            "embed_bits",
            "mtp_bits",
            "out_scales",
            "moe_affinity_eps",
            "ngram_bits",
            "accounting",
            "sec",
        )
    else:
        if args.moe_affinity_eps is not None and float(args.moe_affinity_eps) > 0.0:
            raise ValueError(
                "ExLlamaV3 silently disables -mae in precomputed streamed mode (state=None); "
                "pass --online with --cal-data instead"
            )
        extra: list[str] = []
        if args.out_scales is not None:
            if args.out_scales.strip().lower() == "yaqa":
                raise ValueError(
                    "--out-scales yaqa is not supported in precomputed streamed mode; "
                    "pass --online with --cal-data and --hout-dir"
                )
            extra += ["--out_scales", args.out_scales]
        if args.ngram_bits is not None:
            if isinstance(args.ngram_bits, bool) or not (1 <= int(args.ngram_bits) <= 8):
                raise ValueError(
                    f"--ngram-bits must be an integer in [1, 8], got {args.ngram_bits!r}"
                )
            extra += ["-ngb", str(int(args.ngram_bits))]
        res = streamed_convert(
            args.hf_dir,
            args.work_dir,
            args.out_dir,
            args.bits,
            args.recipe,
            args.head_bits,
            mtp_bits,
            args.embed_bits,
            args.codebook,
            args.stream_repo,
            args.stream_prefix,
            args.stream_tmp,
            args.device,
            args.vision_bits,
            extra=extra or None,
            resident_cap_gb=args.resident_cap_gb,
            allow_below_floor=bool(args.allow_below_floor),
        )
        print_keys = (
            "out_dir",
            "bits",
            "head_bits",
            "embed_bits",
            "mtp_bits",
            "stream",
            "accounting",
            "sec",
        )
    print(json.dumps({k: res[k] for k in print_keys if k in res}, indent=1))
    if args.out_json:
        atomic_write_text(args.out_json, json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
