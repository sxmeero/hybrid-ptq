"""Single CLI entry point for the unified hybrid-ptq workflow.

Commands:
  compile, calibrate, convert, recover, export, eval,
  inspect-hf, build-calib, verify-docs, qa

Examples (GPU host):
  python -m hybrid_ptq.cli compile --model-dir ./models/qwen3_27b --proxy-log p1_convert.log \
      --resident-budget-gb 8.44 --out-recipe recipe.yaml --out-json alloc.json
  python -m hybrid_ptq.cli calibrate role-swap --model-dir ./models/exl3_27b_2.5_p1 \
      --proxy-log p1_convert.log --golden-dir ./challenge/golden/public \
      --out probe.json --update-prior
  python -m hybrid_ptq.cli convert --check-api
  python -m hybrid_ptq.cli convert --hf-dir $HF_27B --recipe recipe.yaml --bits 2.43 \
      --work-dir ./work_p4 --out-dir ./models/exl3_27b_2.5_p4 --resident-cap-gb 8.44
  python -m hybrid_ptq.cli convert --family qwen4_moe capture-hessians ...
  python -m hybrid_ptq.cli recover --hf-dir $HF_27B --exl3-dir ./models/exl3_27b_2.5_p4 \
      --calib-train ... --calib-eval ... --rollout-targets ... --work-dir ./p4_work \
      --out-dir ./models/exl3_27b_2.5_p4_onq --lr-svh 2.5e-4 --steps 80
  python -m hybrid_ptq.cli recover --family qwen4_moe [--stage onq|reference|targets] ...
  python -m hybrid_ptq.cli eval --model-dir ./models/exl3_27b_2.5_p4_onq \
      --tasks ppl,micro,cap50,kld256,kld574,speed --out p4_eval.json
  python -m hybrid_ptq.cli export --model-dir ./models/exl3_27b_2.5_p4_onq --verify \
      --resident-cap-gb 8.44 --out accounting.json
  python -m hybrid_ptq.cli verify-docs --repo-root .
"""

from __future__ import annotations

import os
import sys

HELP = """usage: python -m hybrid_ptq.cli <command> [options]

commands:
  compile      global VRAM DP bit allocation -> EXL3 recipe
  calibrate    calibrate lock [--seed N] | calibrate role-swap [options] | calibrate fit-prior [options]
  convert      streamed stock EXL3 conversion (ExLlamaV3 >= v1.7.6); --family qwen4_moe routes to qwen4_pipeline
  recover      stabilized frozen-trellis OnQ-Scale recovery; --family qwen4_moe [--stage onq|reference|targets]
  export       stock EXL3 export / accounting / load verification
  eval         unified eval suite (ppl,micro,cap50,kld256,kld574,kldheld,speed,parity)
  inspect-hf   read-only Hugging Face checkpoint preflight inspection
  build-calib  build calibration / evaluation datasets
  verify-docs  verify docs Python snippets, 5-way version sync, and release manifest
  qa           run automated QA suite

Run `<command> --help` for command-specific options.
"""


def _extract_flag(argv: list[str], flag: str) -> tuple[str | None, list[str]]:
    """Extract ``--flag value`` or ``--flag=value`` before ``--`` without touching other args."""
    value: str | None = None
    rest: list[str] = []
    prefix = f"{flag}="
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--":
            rest.extend(argv[i:])
            break
        if tok == flag:
            if i + 1 >= len(argv):
                raise ValueError(f"{flag} requires a value")
            value = argv[i + 1]
            i += 2
            continue
        if tok.startswith(prefix):
            value = tok[len(prefix) :]
            i += 1
            continue
        rest.append(tok)
        i += 1
    return value, rest


def cmd_compile(argv: list[str]) -> int:
    from .core import vram_compiler

    return vram_compiler.main(argv)


def cmd_convert(argv: list[str]) -> int:
    family, rest = _extract_flag(argv, "--family")
    if family == "qwen4_moe":
        from .core import qwen4_pipeline

        return qwen4_pipeline.main(rest)
    if family is not None:
        raise ValueError(
            f"unsupported convert --family {family!r} (omit for standard or pass 'qwen4_moe')"
        )
    if argv and argv[0] in ("-h", "--help"):
        print(
            "note: pass `--family qwen4_moe <subcommand> ...` to route to hybrid_ptq.core.qwen4_pipeline.\n"
        )
    from .core import convert_exl3

    return convert_exl3.main(argv)


def cmd_recover(argv: list[str]) -> int:
    family, rest = _extract_flag(argv, "--family")
    if family == "qwen4_moe":
        stage, stage_rest = _extract_flag(rest, "--stage")
        if stage is None or stage == "onq":
            from .core import qwen4_onq

            return qwen4_onq.main(stage_rest)
        if stage == "reference":
            from .core import qwen4_reference

            return qwen4_reference.main(stage_rest)
        if stage == "targets":
            from .core import qwen4_targets

            return qwen4_targets.main(stage_rest)
        raise ValueError(
            f"unknown qwen4_moe recover --stage {stage!r} (expected 'onq', 'reference', or 'targets')"
        )
    if family is not None:
        raise ValueError(
            f"unsupported recover --family {family!r} (omit for standard or pass 'qwen4_moe')"
        )
    if argv and argv[0] in ("-h", "--help"):
        print(
            "note: pass `--family qwen4_moe [--stage onq|reference|targets] ...` "
            "to route to qwen4_onq / qwen4_reference / qwen4_targets.\n"
        )
    from .core import onq_trainer

    return onq_trainer.main(argv)


def cmd_eval(argv: list[str]) -> int:
    from .core import eval_suite

    return eval_suite.main(argv)


def cmd_export(argv: list[str]) -> int:
    from .core import export_stock

    return export_stock.main(argv)


def cmd_inspect_hf(argv: list[str]) -> int:
    from .core import preflight

    return preflight.main(argv)


def cmd_build_calib(argv: list[str]) -> int:
    from .core import calib_builder

    return calib_builder.main(argv)


def cmd_verify_docs(argv: list[str]) -> int:
    from .core import verify_docs

    return verify_docs.main(argv)


def cmd_qa(argv: list[str]) -> int:
    from .qa import runner

    return runner.main(argv)


def cmd_calibrate(argv: list[str]) -> int:
    import argparse

    from .core import calibrate

    if not argv or argv[0] in ("-h", "--help"):
        print(
            "usage: calibrate role-swap [options] | calibrate fit-prior [options] | calibrate lock [--seed N]"
        )
        return 0
    sub = argv[0]
    rest = argv[1:]
    if sub == "lock":
        ap = argparse.ArgumentParser()
        ap.add_argument("--seed", type=int, default=1234)
        args = ap.parse_args(rest)
        print(calibrate.set_deterministic(args.seed))
        return 0
    if sub == "fit-prior":
        import json
        from pathlib import Path

        from .core.atomic_io import atomic_write_text

        ap = argparse.ArgumentParser(
            description="Fit prior role weights from a role-swap probe JSON"
        )
        ap.add_argument("--probe-json", required=True)
        ap.add_argument("--prior", required=True)
        ap.add_argument("--out", required=True)
        ap.add_argument("--n-layers", type=int, default=None)
        args = ap.parse_args(rest)
        prior = json.loads(Path(args.prior).read_text(encoding="utf-8"))
        results = json.loads(Path(args.probe_json).read_text(encoding="utf-8"))
        fit = calibrate.fit_prior_from_probe(results, prior, n_layers=args.n_layers)
        new_prior = calibrate.apply_fit_to_prior(prior, fit, results)
        atomic_write_text(args.out, json.dumps(new_prior, indent=2) + "\n")
        print(
            json.dumps(
                {
                    "role_weights": new_prior["role_weights"],
                    "fit": {
                        k: fit[k]
                        for k in (
                            "sensitivity_metric",
                            "clip_range",
                            "role_weights_empirical",
                            "n_swaps",
                        )
                    },
                },
                indent=1,
            )
        )
        return 0
    if sub != "role-swap":
        print(f"unknown calibrate subcommand: {sub}", file=sys.stderr)
        return 2
    ap = argparse.ArgumentParser(description="Quantized-base role-swap KLD probe")
    ap.add_argument("--model-dir", required=True, help="quantized base EXL3 model (e.g. P1)")
    ap.add_argument("--prior", default=None)
    ap.add_argument("--adapter", default="qwen3_hybrid")
    ap.add_argument("--proxy-log", default=None, help="measured EXL3 proxy errors (log/JSON)")
    ap.add_argument(
        "--golden-dir", default=os.environ.get("HYBRID_PTQ_GOLDEN_DIR", "./challenge/golden/public")
    )
    ap.add_argument(
        "--score-py", default=os.environ.get("HYBRID_PTQ_SCORE_PY", "./challenge/tools/score.py")
    )
    ap.add_argument("--n-docs", type=int, default=32)
    ap.add_argument("--min-tokens", type=int, default=128)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--swap-bits", type=float, default=2.0)
    ap.add_argument(
        "--pooled",
        action="store_true",
        help="degrade 3 sampled layers per role in one config (higher SNR role weights)",
    )
    ap.add_argument("--kv-bits", type=int, default=0)
    ap.add_argument(
        "--roles",
        nargs="+",
        default=["ssm_in", "ssm_gate", "ssm_out", "mlp_up_gate", "mlp_down", "attn_kv", "attn_qo"],
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--update-prior", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args(rest)
    calibrate.run_role_swap_probe(args)
    return 0


COMMANDS = {
    "compile": cmd_compile,
    "calibrate": cmd_calibrate,
    "convert": cmd_convert,
    "recover": cmd_recover,
    "export": cmd_export,
    "eval": cmd_eval,
    "inspect-hf": cmd_inspect_hf,
    "build-calib": cmd_build_calib,
    "verify-docs": cmd_verify_docs,
    "qa": cmd_qa,
}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(HELP)
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd not in COMMANDS:
        print(f"unknown command {cmd!r}\n{HELP}", file=sys.stderr)
        return 2
    try:
        return COMMANDS[cmd](rest)
    except ImportError as exc:
        print(
            f"error: missing optional dependency ({exc}); "
            "install GPU/calibration extras with: pip install 'hybrid-ptq[gpu]'",
            file=sys.stderr,
        )
        return 2
    except (ValueError, KeyError, OSError, OverflowError, RuntimeError, AssertionError) as exc:
        msg = exc.args[0] if exc.args else str(exc)
        print(f"error: {msg}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
