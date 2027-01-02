"""Focused CPU unit tests for runnable HF ``--capture`` mode in ``hout_diag``."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import save_file

from hybrid_ptq.core import hout_diag


@contextmanager
def _patch_modules(mods: dict[str, object]):
    missing = object()
    saved = {k: sys.modules.get(k, missing) for k in mods}
    sys.modules.update(mods)
    try:
        yield
    finally:
        for k, orig in saved.items():
            if orig is missing:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = orig  # type: ignore[assignment]


class _SyntheticDecoderBlock(nn.Module):
    def __init__(self, hidden: int, inter: int) -> None:
        super().__init__()
        self.proj_in = nn.Linear(hidden, inter, bias=False)
        self.proj_out = nn.Linear(inter, hidden, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, None]:
        del position_ids, use_cache
        h = hidden_states + self.proj_out(torch.relu(self.proj_in(hidden_states)))
        return (h, None)


class _SyntheticHFModel(nn.Module):
    def __init__(
        self, vocab: int = 16, hidden: int = 8, inter: int = 12, n_layers: int = 2
    ) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, hidden)
        self.model.layers = nn.ModuleList(
            [_SyntheticDecoderBlock(hidden, inter) for _ in range(n_layers)]
        )
        self.model.norm = nn.LayerNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)


class TestHoutDiagHFCapture(unittest.TestCase):
    def test_main_capture_end_to_end_safetensors_and_zero_grads(self):
        torch.manual_seed(42)
        vocab, hidden, inter = 16, 8, 12
        fake_model = _SyntheticHFModel(vocab=vocab, hidden=hidden, inter=inter, n_layers=2)
        # Ensure capture explicitly freezes parameters even if they start trainable.
        for p in fake_model.parameters():
            p.requires_grad_(True)

        fake_auto = types.SimpleNamespace(from_pretrained=lambda *_a, **_kw: fake_model)
        fake_transformers = types.SimpleNamespace(AutoModelForCausalLM=fake_auto)

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            cal_path = tdp / "cal_data.safetensors"
            out_dir = tdp / "hout_out"
            input_ids = torch.randint(0, vocab, (4, 10), dtype=torch.int64)
            lengths = torch.tensor([6, 8, 10, 5], dtype=torch.int64)
            save_file({"input_ids": input_ids, "lengths": lengths}, str(cal_path))

            buf = io.StringIO()
            with _patch_modules({"transformers": fake_transformers}), redirect_stdout(buf):
                rc = hout_diag.main(
                    [
                        "--capture",
                        "--hf-dir",
                        str(tdp / "fake_hf"),
                        "--cal-data",
                        str(cal_path),
                        "--out-dir",
                        str(out_dir),
                        "--micro-batch-rows",
                        "2",
                        "--seq-len",
                        "8",
                        "--n-samples",
                        "4",
                        "--lm-head-chunk-rows",
                        "4",
                        "--device",
                        "cpu",
                        "--seed",
                        "7",
                    ]
                )
            self.assertEqual(rc, 0)
            manifest = json.loads(buf.getvalue())
            self.assertEqual(manifest["schema"], hout_diag.HOUT_SCHEMA)
            self.assertEqual(manifest["n_rows"], 4)
            self.assertEqual(manifest["n_keys"], 5)
            self.assertTrue((out_dir / "manifest.json").is_file())

            report = hout_diag.validate_hout_dir(out_dir)
            self.assertTrue(report["ok"])
            self.assertFalse(report["has_hin"])
            self.assertEqual(report["n_files"], 5)
            self.assertEqual(report["zero_keys"], [])

            for name, p in fake_model.named_parameters():
                self.assertFalse(p.requires_grad, name)
                self.assertIsNone(p.grad, name)

    def test_capture_from_hf_pt_input_and_tied_head_and_wrappers(self):
        torch.manual_seed(9)
        vocab, hidden, inter = 12, 6, 8

        # Build a VLM-like wrapper with tied lm_head (absent attribute).
        class _VLMWrapper(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = nn.Module()
                self.model.language_model = nn.Module()
                self.model.language_model.embed_tokens = nn.Embedding(vocab, hidden)
                self.model.language_model.layers = nn.ModuleList(
                    [_SyntheticDecoderBlock(hidden, inter)]
                )
                self.model.language_model.norm = nn.LayerNorm(hidden)

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            cal_pt = tdp / "cal.pt"
            out_dir = tdp / "hout_pt"
            torch.save(
                {
                    "input_ids": torch.randint(0, vocab, (3, 7), dtype=torch.int64),
                    "seg_lens": torch.tensor([5, 7, 4], dtype=torch.int64),
                },
                str(cal_pt),
            )
            manifest = hout_diag.capture_hout_diag_from_hf(
                tdp / "unused",
                cal_pt,
                out_dir,
                micro_batch_rows=2,
                seq_len=6,
                n_samples=2,
                lm_head_chunk_rows=4,
                device="cpu",
                max_rows=2,
                model_loader=lambda *_a, **_kw: _VLMWrapper(),
            )
            self.assertEqual(manifest["n_rows"], 2)
            self.assertEqual(
                manifest["keys"],
                [
                    "lm_head",
                    "model.language_model.layers.0.proj_in",
                    "model.language_model.layers.0.proj_out",
                ],
            )
            self.assertTrue(manifest["validation"]["ok"])
            self.assertFalse(manifest["validation"]["has_hin"])

        # Verify Nemotron-style backbone prefix resolution.
        class _BackboneWrapper(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.language_model = nn.Module()
                self.language_model.backbone = nn.Module()
                self.language_model.backbone.embeddings = nn.Embedding(vocab, hidden)
                self.language_model.backbone.layers = nn.ModuleList(
                    [_SyntheticDecoderBlock(hidden, inter)]
                )
                self.language_model.backbone.norm_f = nn.LayerNorm(hidden)
                self.lm_head = nn.Linear(hidden, vocab, bias=False)

        _, layers, norm, head, prefixes = hout_diag._resolve_hf_model_parts(_BackboneWrapper())
        self.assertEqual(len(layers), 1)
        self.assertIsNotNone(norm)
        self.assertIsNotNone(head)
        self.assertEqual(prefixes, ["language_model.backbone.layers.0"])

    def test_torch_and_transformers_free_cli_help_and_dry_run(self):
        repo_root = str(Path(__file__).resolve().parents[2])
        for cli_args in (["--help"], ["--dry-run"]):
            code = (
                "import runpy, sys\n"
                f"sys.argv = ['hybrid_ptq.core.hout_diag', *{cli_args!r}]\n"
                "try:\n"
                "    runpy.run_module('hybrid_ptq.core.hout_diag', run_name='__main__')\n"
                "    rc = 0\n"
                "except SystemExit as e:\n"
                "    rc = e.code\n"
                "assert rc == 0, f'unexpected rc={rc}'\n"
                "assert 'torch' not in sys.modules, 'torch eagerly imported'\n"
                "assert 'transformers' not in sys.modules, 'transformers eagerly imported'\n"
                "assert 'safetensors' not in sys.modules, 'safetensors eagerly imported'\n"
            )
            proc = subprocess.run(
                [sys.executable, "-c", code],
                cwd=repo_root,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)

    def test_capture_missing_required_flags_exits_nonzero(self):
        for args in (
            ["--capture"],
            ["--capture", "--hf-dir", "m", "--cal-data", "c.safetensors"],
            ["--capture", "--hf-dir", "m", "--out-dir", "o"],
            ["--capture", "--cal-data", "c.safetensors", "--out-dir", "o"],
            [],
        ):
            err = io.StringIO()
            with redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
                hout_diag.main(args)
            self.assertNotEqual(ctx.exception.code, 0, f"expected non-zero for {args}")


if __name__ == "__main__":
    unittest.main()
