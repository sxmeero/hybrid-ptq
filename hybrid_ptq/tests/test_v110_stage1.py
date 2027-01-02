"""CPU unit tests for Batch 2 Workstream B: 24 GB-safe hout_diag capture & Stage-1 stack."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from unittest import mock

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file

from hybrid_ptq.core import calibrate, convert_exl3, hout_diag, qwen4_pipeline


@contextmanager
def _patch_modules(mods: dict[str, object]):
    """Temporarily replace only the named keys in ``sys.modules``.

    Unlike ``mock.patch.dict(sys.modules, ...)``, this does not evict unrelated
    submodules (e.g. ``torch._dynamo``) that PyTorch lazily imports inside the block.
    """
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


class _SyntheticStackedMoELayer(nn.Module):
    """Dense attention proj + stacked 3-D MoE experts (SwiGLU or gateless relu2)."""

    def __init__(
        self,
        hidden: int,
        inter: int,
        n_experts: int,
        *,
        gated: bool = True,
        out_first: bool = True,
        prefix: str = "model.language_model.layers.0.mlp",
    ):
        super().__init__()
        self.norm_proj = nn.Linear(hidden, hidden, bias=False)
        self.gated = gated
        self.out_first = out_first
        self.prefix = prefix
        self.n_experts = n_experts
        self.experts = nn.Module()
        if gated:
            shape_up = (
                (n_experts, 2 * inter, hidden) if out_first else (n_experts, hidden, 2 * inter)
            )
            self.experts.gate_up_proj = nn.Parameter(torch.randn(*shape_up) * 0.2)
        else:
            shape_up = (n_experts, inter, hidden) if out_first else (n_experts, hidden, inter)
            self.experts.up_proj = nn.Parameter(torch.randn(*shape_up) * 0.2)
        shape_down = (n_experts, hidden, inter) if out_first else (n_experts, inter, hidden)
        self.experts.down_proj = nn.Parameter(torch.randn(*shape_down) * 0.2)
        self.out_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm_proj(x)
        flat_n = h.shape[0] * h.shape[1]
        # Deterministic round-robin routing hitting every expert cleanly.
        idx = (torch.arange(flat_n, device=h.device) % self.n_experts).unsqueeze(-1)
        w = torch.ones((flat_n, 1), dtype=h.dtype, device=h.device)
        layout = "out_first" if self.out_first else "in_first"
        act = "silu" if self.gated else "relu2"
        moe_out = hout_diag.run_stacked_experts_with_hout(
            self.experts,
            h,
            idx,
            w,
            self.prefix,
            gated=self.gated,
            activation=act,
            weight_layout=layout,
        )
        return self.out_proj(h + moe_out)


class TestHoutDiagMemoryEstimate(unittest.TestCase):
    def test_memory_estimates_fit_24gb_at_micro_batch_8(self):
        for name, preset in hout_diag.DRY_RUN_PRESETS.items():
            est = hout_diag.estimate_hout_capture_memory(seq_len=2048, micro_batch_rows=8, **preset)
            self.assertEqual(est["weight_grad_bytes"], 0, name)
            self.assertLessEqual(est["host_total_gb"], 25.0, f"{name} host={est['host_total_gb']}")
            self.assertLessEqual(est["peak_vram_gb"], 20.0, f"{name} vram={est['peak_vram_gb']}")
            self.assertTrue(est["fits_host_ram"], name)
            self.assertTrue(est["fits_vram"], name)
            self.assertTrue(est["fits_24gb"], name)

        # Verify exact host boundary formula on Qwen4 4-stream HC: 40 * 8 * 2048 * 2048 * 4 * 2
        q4 = hout_diag.estimate_hout_capture_memory(
            n_layers=40,
            hidden_size=2048,
            seq_len=2048,
            micro_batch_rows=8,
            n_streams=4,
            max_layer_params=822_000_000,
            n_experts=256,
            expert_inter=512,
        )
        expected_q4_bytes = 40 * 8 * 2048 * 2048 * 4 * 2
        self.assertEqual(q4["host_boundary_bytes"], expected_q4_bytes)

        # Bolt-74B (496 experts) at micro_batch_rows=16 also stays <= 25 GB host & <= 20 GB VRAM
        bolt_16 = hout_diag.estimate_hout_capture_memory(
            seq_len=2048, micro_batch_rows=16, **hout_diag.DRY_RUN_PRESETS["bolt_74b"]
        )
        self.assertLessEqual(bolt_16["host_total_gb"], 25.0)
        self.assertLessEqual(bolt_16["peak_vram_gb"], 20.0)

    def test_memory_estimate_validation_and_dry_run_cli(self):
        with self.assertRaises(ValueError):
            hout_diag.estimate_hout_capture_memory(0, 2048, 2048)
        with self.assertRaises(ValueError):
            hout_diag.estimate_hout_capture_memory(4, 2048, 2048, micro_batch_rows=True)  # type: ignore[arg-type]
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = hout_diag.main(["--dry-run", "--micro-batch-rows", "8", "--seq-len", "2048"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(set(payload.keys()), {"qwen38_27b", "qwen4_35b_a3b", "bolt_74b"})


class TestHoutDiagCaptureAndSchema(unittest.TestCase):
    def test_mc_fisher_chunked_valid_vocab_masking_and_zero_weight_grad(self):
        torch.manual_seed(7)
        hidden = torch.randn(10, 6)
        head = nn.Linear(6, 12, bias=False)
        for p in head.parameters():
            p.requires_grad_(False)

        def lm_head_fn(h_in: torch.Tensor) -> torch.Tensor:
            logits = head(h_in).clone()
            # Poison padded tail [8:] so unmasked softmax would completely collapse there.
            logits[..., 8:] = 1e4
            return logits

        gen1 = torch.Generator(device="cpu").manual_seed(123)
        g1 = hout_diag.compute_mc_fisher_grad_hidden(
            hidden, lm_head_fn, n_samples=4, chunk_rows=4, valid_vocab=8, generator=gen1
        )
        self.assertEqual(tuple(g1.shape), tuple(hidden.shape))
        self.assertEqual(g1.dtype, torch.float32)
        self.assertTrue(torch.isfinite(g1).all().item())
        self.assertGreater(float(g1.abs().sum().item()), 0.0)
        self.assertIsNone(head.weight.grad)

        # Changing masked tail logits from 1e4 to -1e4 must yield identical Fisher gradient.
        def lm_head_fn_alt(h_in: torch.Tensor) -> torch.Tensor:
            logits = head(h_in).clone()
            logits[..., 8:] = -1e4
            return logits

        gen2 = torch.Generator(device="cpu").manual_seed(123)
        g2 = hout_diag.compute_mc_fisher_grad_hidden(
            hidden, lm_head_fn_alt, n_samples=4, chunk_rows=4, valid_vocab=8, generator=gen2
        )
        self.assertTrue(torch.allclose(g1, g2, atol=1e-6))

        # Verify empirical E[g_mc^2] matches exact Fisher diagonal analytically (S=4).
        h_one = torch.randn(1, 4)
        w = torch.randn(4, 6)
        p = torch.softmax(h_one @ w, dim=-1).squeeze(0)
        exact_fisher_diag = (w.pow(2) @ p) - (w @ p).pow(2)
        gen_mc = torch.Generator(device="cpu").manual_seed(99)
        n_trials = 600
        est = torch.zeros(4)
        for _ in range(n_trials):
            g = hout_diag.compute_mc_fisher_grad_hidden(
                h_one, lambda x: x @ w, n_samples=4, chunk_rows=4, generator=gen_mc
            )
            est += g.squeeze(0).pow(2)
        est /= float(n_trials)
        self.assertTrue(torch.allclose(est, exact_fisher_diag, rtol=0.25, atol=0.05))

    def test_capture_stacked_3d_moe_swiglu_and_gateless_relu2(self):
        torch.manual_seed(11)
        hidden, inter, n_experts, vocab, valid_vocab = 8, 6, 2, 14, 10
        layer0 = _SyntheticStackedMoELayer(
            hidden,
            inter,
            n_experts,
            gated=True,
            out_first=True,
            prefix="model.language_model.layers.0.mlp",
        )
        layer1 = _SyntheticStackedMoELayer(
            hidden,
            inter,
            n_experts,
            gated=False,
            out_first=False,
            prefix="model.language_model.layers.1.mlp",
        )
        head = nn.Linear(hidden, vocab, bias=False)
        for p in head.parameters():
            p.requires_grad_(False)

        def lm_head_fn(h_in: torch.Tensor) -> torch.Tensor:
            logits = head(h_in).clone()
            logits[..., valid_vocab:] = 500.0
            return logits

        # Force requires_grad=True before capture to verify capture freezes every weight.
        for lyr in (layer0, layer1):
            for p in lyr.parameters():
                p.requires_grad_(True)

        inputs = [torch.randn(1, 6, hidden) for _ in range(4)]
        gen = torch.Generator(device="cpu").manual_seed(77)
        with tempfile.TemporaryDirectory() as td:
            manifest = hout_diag.capture_hout_diag_from_layers(
                [layer0, layer1],
                inputs,
                lm_head_fn,
                td,
                layer_prefixes=[
                    "model.language_model.layers.0",
                    "model.language_model.layers.1",
                ],
                micro_batch_rows=2,
                n_samples=4,
                lm_head_chunk_rows=4,
                valid_vocab=valid_vocab,
                device="cpu",
                generator=gen,
            )
            self.assertEqual(manifest["schema"], "exllamav3_hout_diag_v1")
            self.assertTrue(manifest["validation"]["ok"])
            self.assertFalse(manifest["validation"]["has_hin"])

            # Every weight across all layers and head stayed frozen with ZERO grad allocated.
            for lyr in (layer0, layer1, head):
                for name, p in lyr.named_parameters():
                    self.assertFalse(p.requires_grad, name)
                    self.assertIsNone(p.grad, name)

            expected_keys = {
                "model.language_model.layers.0.norm_proj": hidden,
                "model.language_model.layers.0.out_proj": hidden,
                "model.language_model.layers.1.norm_proj": hidden,
                "model.language_model.layers.1.out_proj": hidden,
            }
            for e in range(n_experts):
                expected_keys[f"model.language_model.layers.0.mlp.experts.{e}.gate_proj"] = inter
                expected_keys[f"model.language_model.layers.0.mlp.experts.{e}.up_proj"] = inter
                expected_keys[f"model.language_model.layers.0.mlp.experts.{e}.down_proj"] = hidden
                expected_keys[f"model.language_model.layers.1.mlp.experts.{e}.up_proj"] = inter
                expected_keys[f"model.language_model.layers.1.mlp.experts.{e}.down_proj"] = hidden

            for k, dim in expected_keys.items():
                f = Path(td) / f"{k}.safetensors"
                self.assertTrue(f.is_file(), f"missing {f.name}")
                with safe_open(str(f), framework="pt", device="cpu") as sf:
                    self.assertEqual(list(sf.keys()), ["hout_diag"], f.name)
                    t = sf.get_tensor("hout_diag")
                self.assertEqual(t.dtype, torch.float32)
                self.assertEqual(tuple(t.shape), (dim,))
                self.assertTrue(torch.isfinite(t).all().item())
                self.assertTrue((t > 0).all().item(), f"{k} expected strictly positive hout_diag")

            # CLI --validate works on the produced directory.
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = hout_diag.main(["--validate", td])
            self.assertEqual(rc, 0)
            self.assertTrue(json.loads(buf.getvalue())["ok"])

    def test_unroll_stacked_expert_hout_modes_and_validation(self):
        accum: dict[str, torch.Tensor] = {}
        g_gu = torch.arange(1, 25, dtype=torch.float32).reshape(2, 3, 4)
        ids = torch.tensor([0, 1, 0], dtype=torch.long)
        hout_diag.unroll_stacked_expert_hout(
            "m.layers.0.mlp",
            {"gate_up_proj": g_gu, "down_proj": torch.ones((3, 5), dtype=torch.float32)},
            accum,
            gated=True,
            expert_ids={"gate_up_proj": None, "down_proj": ids},
        )
        self.assertEqual(tuple(accum["m.layers.0.mlp.experts.0.gate_proj"].shape), (2,))
        self.assertEqual(tuple(accum["m.layers.0.mlp.experts.0.up_proj"].shape), (2,))
        self.assertTrue(
            torch.equal(accum["m.layers.0.mlp.experts.0.down_proj"], torch.full((5,), 2.0))
        )
        self.assertTrue(
            torch.equal(accum["m.layers.0.mlp.experts.1.down_proj"], torch.full((5,), 1.0))
        )
        with self.assertRaises(ValueError):
            hout_diag.unroll_stacked_expert_hout(
                "m.layers.0.mlp", {"gate_up_proj": g_gu}, {}, gated=False
            )

    def test_validate_hout_dir_rejects_bad_schemas(self):
        with self.assertRaises(ValueError):
            hout_diag.validate_hout_dir("/nonexistent/hout_dir")
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            with self.assertRaises(ValueError):
                hout_diag.validate_hout_dir(d)  # empty

            cases = [
                ("hin", {"hin": torch.ones(4, dtype=torch.float32)}),
                ("both", {"hout_diag": torch.ones(4, dtype=torch.float32), "hin": torch.zeros(1)}),
                ("extra", {"hout_diag": torch.ones(4, dtype=torch.float32), "x": torch.zeros(1)}),
                ("missing", {"other": torch.ones(4, dtype=torch.float32)}),
                ("2d", {"hout_diag": torch.ones((2, 2), dtype=torch.float32)}),
                ("fp16", {"hout_diag": torch.ones(4, dtype=torch.float16)}),
                ("nan", {"hout_diag": torch.tensor([1.0, float("nan")], dtype=torch.float32)}),
                ("inf", {"hout_diag": torch.tensor([1.0, float("inf")], dtype=torch.float32)}),
                ("neg", {"hout_diag": torch.tensor([1.0, -0.01], dtype=torch.float32)}),
            ]
            for name, tensors in cases:
                sub = d / name
                sub.mkdir()
                save_file(tensors, str(sub / "k.safetensors"))
                with self.assertRaises(ValueError, msg=f"case {name} should fail"):
                    hout_diag.validate_hout_dir(sub)


class TestStage1ConvertAndQwen4Pipeline(unittest.TestCase):
    def test_convert_exl3_stage1_argv_and_api_flags(self):
        # Default call stays bit-identical to pre-Stage-1 argv.
        base = convert_exl3.build_convert_argv("/hf", "/work", "/out", 2.5, "/rcp.yaml")
        self.assertEqual(
            base,
            [
                "-i",
                "/hf",
                "-w",
                "/work",
                "-o",
                "/out",
                "-b",
                "2.5",
                "-hb",
                "6.0",
                "-mb",
                "5.0",
                "-eb",
                "16",
                "-cb",
                "mul1",
                "-d",
                "0",
                "--recipe",
                "/rcp.yaml",
            ],
        )

        # Online Stage-1 argv emits -cd, --hessians, --out_scales yaqa, -mae 0.05, -ngb 4|6|8.
        for ngb in (4, 6, 8):
            argv = convert_exl3.build_convert_argv(
                "/hf",
                "/work",
                "/out",
                2.5,
                "/rcp.yaml",
                out_scales="yaqa",
                hout_dir="/hout",
                cal_data="/cal.safetensors",
                moe_affinity_eps=0.05,
                ngram_bits=ngb,
                precomputed_hessians=False,
            )
            self.assertIn("-cd", argv)
            self.assertEqual(argv[argv.index("-cd") + 1], "/cal.safetensors")
            self.assertIn("--hessians", argv)
            self.assertEqual(argv[argv.index("--hessians") + 1], "/hout")
            self.assertIn("--out_scales", argv)
            self.assertEqual(argv[argv.index("--out_scales") + 1], "yaqa")
            self.assertIn("-mae", argv)
            self.assertEqual(argv[argv.index("-mae") + 1], "0.05")
            self.assertIn("-ngb", argv)
            self.assertEqual(argv[argv.index("-ngb") + 1], str(ngb))
            self.assertNotIn("-mar", argv)

        # Precomputed mode loudly rejects -mae > 0 and nonexistent -mar.
        with self.assertRaises(ValueError):
            convert_exl3.build_convert_argv(
                "/hf",
                "/work",
                "/out",
                2.5,
                None,
                moe_affinity_eps=0.05,
                precomputed_hessians=True,
            )
        with self.assertRaises(ValueError):
            convert_exl3.build_convert_argv(
                "/hf", "/work", "/out", 2.5, None, extra=["-mar", "0.1"]
            )
        with self.assertRaises(ValueError):
            convert_exl3.build_convert_argv(
                "/hf", "/work", "/out", 2.5, None, moe_affinity_eps=-0.1
            )
        with self.assertRaises(ValueError):
            convert_exl3.build_convert_argv("/hf", "/work", "/out", 2.5, None, ngram_bits=9)
        with self.assertRaises(ValueError):
            convert_exl3.build_convert_argv("/hf", "/work", "/out", 2.5, None, out_scales="   ")

        # check_exllamav3_api reports Stage-1 flags.
        help_txt = "--recipe -eb -hb -mb -cb --out_scales -mae --moe_affinity_eps -cd -ngb"
        fake_cm = types.SimpleNamespace(
            parser=types.SimpleNamespace(format_help=lambda: help_txt),
            prepare=object(),
            main=object(),
            get_H_data=object(),
            make_quant_args=object(),
            get_base_model=object(),
            save_tensor=object(),
        )
        fake_alloc = types.SimpleNamespace(
            create_q_strategy=object(), create_q_strategy_from_recipe=object()
        )
        fake_mods = types.SimpleNamespace(Linear=object())
        fake_conv = types.SimpleNamespace(convert_model=fake_cm, allocation=fake_alloc)
        fake_exl3 = types.SimpleNamespace(
            __file__=str(Path(__file__)), conversion=fake_conv, modules=fake_mods
        )
        mods = {
            "exllamav3": fake_exl3,
            "exllamav3.conversion": fake_conv,
            "exllamav3.conversion.convert_model": fake_cm,
            "exllamav3.conversion.allocation": fake_alloc,
            "exllamav3.modules": fake_mods,
        }
        with (
            _patch_modules(mods),
            mock.patch.object(convert_exl3, "get_exllamav3_version", return_value="1.8.0"),
        ):
            info = convert_exl3.check_exllamav3_api()
        for fl in ("--out_scales", "-mae", "--moe_affinity_eps", "-cd", "-ngb"):
            self.assertTrue(info["stage1_flags"][fl], fl)
            self.assertTrue(info["flags"][fl], fl)

    def test_convert_exl3_online_rejects_hin_and_keeps_state_live(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            cal_path = tdp / "cal.safetensors"
            save_file({"cal_data": torch.zeros((2, 4), dtype=torch.int64)}, str(cal_path))
            bad_hout = tdp / "bad_hout"
            bad_hout.mkdir()
            save_file(
                {"hin": torch.zeros(1, dtype=torch.float32)}, str(bad_hout / "l0.safetensors")
            )
            good_hout = tdp / "good_hout"
            hout_diag.save_hout_dir({"l0.up_proj": torch.ones(4, dtype=torch.float32)}, good_hout)

            parsed: dict = {}
            orig_get_h = object()
            fake_cm = types.SimpleNamespace(
                parser=types.SimpleNamespace(
                    parse_args=lambda a: parsed.setdefault("argv", a) or a
                ),
                prepare=lambda a: (a, "LIVE_STATE", True, None),
                main=lambda a, s: parsed.setdefault("state", s),
                get_H_data=orig_get_h,
            )
            fake_conv = types.SimpleNamespace(convert_model=fake_cm)
            fake_exl3 = types.SimpleNamespace(conversion=fake_conv)
            mods = {
                "exllamav3": fake_exl3,
                "exllamav3.conversion": fake_conv,
                "exllamav3.conversion.convert_model": fake_cm,
            }
            with _patch_modules(mods):
                with self.assertRaises(ValueError):
                    convert_exl3.online_convert(
                        str(tdp),
                        str(tdp / "work"),
                        str(tdp / "out"),
                        2.5,
                        str(cal_path),
                        hout_dir=str(bad_hout),
                    )
                with mock.patch.object(
                    convert_exl3,
                    "analyze_exl3",
                    return_value={"resident_gb_excl_mtp_host_embed": 8.0},
                ):
                    res = convert_exl3.online_convert(
                        str(tdp),
                        str(tdp / "work"),
                        str(tdp / "out"),
                        2.5,
                        str(cal_path),
                        hout_dir=str(good_hout),
                        out_scales="yaqa",
                        moe_affinity_eps=0.05,
                        ngram_bits=6,
                        resident_cap_gb=8.5,
                    )
            self.assertIs(fake_cm.get_H_data, orig_get_h)
            self.assertEqual(parsed["state"], "LIVE_STATE")
            self.assertEqual(res["mode"], "online")
            self.assertIn("-cd", parsed["argv"])
            self.assertIn("--hessians", parsed["argv"])
            self.assertIn("-mae", parsed["argv"])
            self.assertNotIn("-mar", parsed["argv"])

    def test_qwen4_pipeline_online_precomputed_and_1207_mtp_snapshot(self):
        self.assertEqual(qwen4_pipeline.QWEN4_1207_MTP_COMMIT, "c93e56b887")
        for ngb in (4, 6, 8):
            argv = qwen4_pipeline.build_convert_qwen4_argv(
                "/hf",
                "/out",
                "/work",
                "/rcp.yaml",
                2.5,
                hessian_mode="online",
                cal_data="/cal.safetensors",
                hout_dir="/hout",
                out_scales="yaqa",
                moe_affinity_eps=0.05,
                ngram_bits=ngb,
                ngram_path="/out/ngram_embedding.safetensors",
            )
            self.assertIn("-cd", argv)
            self.assertEqual(argv[argv.index("-cd") + 1], "/cal.safetensors")
            self.assertIn("--hessians", argv)
            self.assertEqual(argv[argv.index("--hessians") + 1], "/hout")
            self.assertIn("--out_scales", argv)
            self.assertEqual(argv[argv.index("--out_scales") + 1], "yaqa")
            self.assertIn("-mae", argv)
            self.assertEqual(argv[argv.index("-mae") + 1], "0.05")
            self.assertIn("-ngb", argv)
            self.assertEqual(argv[argv.index("-ngb") + 1], str(ngb))
            self.assertNotIn("-hess", argv)
            self.assertNotIn("-mar", argv)

        # Precomputed mode rejects -mae > 0 loudly.
        with self.assertRaises(ValueError):
            qwen4_pipeline.build_convert_qwen4_argv(
                "/hf",
                "/out",
                "/work",
                "/rcp.yaml",
                2.5,
                hessian_mode="precomputed",
                hessian_store="/store",
                moe_affinity_eps=0.05,
            )
        # Online mode requires cal_data.
        with self.assertRaises(ValueError):
            qwen4_pipeline.build_convert_qwen4_argv(
                "/hf", "/out", "/work", "/rcp.yaml", 2.5, hessian_mode="online"
            )

        # Mocked convert_qwen4(hessian_mode="online") skips probe_dir & get_H_data monkeypatch
        # and defaults cs_search=5 when ngram_bits <= 6.
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            cal_path = tdp / "cal.safetensors"
            save_file({"cal_data": torch.zeros((2, 4), dtype=torch.int64)}, str(cal_path))
            hout_dir = tdp / "hout"
            hout_diag.save_hout_dir({"l0.up_proj": torch.ones(4, dtype=torch.float32)}, hout_dir)
            seen: dict = {}
            orig_get_h = object()
            fake_cm = types.SimpleNamespace(
                parser=types.SimpleNamespace(parse_args=lambda a: seen.setdefault("argv", a) or a),
                prepare=lambda a: (a, "STATE", True, None),
                main=lambda a, s: seen.setdefault("main_get_h", fake_cm.get_H_data),
                get_H_data=orig_get_h,
            )
            fake_conv = types.SimpleNamespace(convert_model=fake_cm)
            fake_exl3 = types.SimpleNamespace(conversion=fake_conv)
            mods = {
                "exllamav3": fake_exl3,
                "exllamav3.conversion": fake_conv,
                "exllamav3.conversion.convert_model": fake_cm,
            }

            def _fake_prep(_hf, out_d, ngram_bits=8, device=0, cs_search=None):
                seen["cs_search"] = cs_search
                return str(Path(out_d) / "ngram_embedding.safetensors")

            with (
                _patch_modules(mods),
                mock.patch.object(
                    qwen4_pipeline,
                    "_require_exllamav3_floor",
                    return_value={"version": "1.8.0", "api_ok": True},
                ),
                mock.patch.object(qwen4_pipeline, "prepare_ngram_file", side_effect=_fake_prep),
                mock.patch.object(
                    qwen4_pipeline, "qwen4_ple_quant_patch", lambda: mock.MagicMock()
                ),
                mock.patch.object(qwen4_pipeline, "make_probe_dir") as probe_mock,
                mock.patch.object(
                    qwen4_pipeline,
                    "analyze_exl3",
                    return_value={
                        "resident_gb_excl_mtp_host_embed": 11.0,
                        "ngram_sidecar_gb_excluded": 15.0,
                    },
                ),
            ):
                res = qwen4_pipeline.convert_qwen4(
                    str(tdp),
                    str(tdp / "out"),
                    str(tdp / "work"),
                    str(tdp / "rcp.yaml"),
                    None,
                    2.5,
                    ngram_bits=6,
                    hessian_mode="online",
                    cal_data=str(cal_path),
                    hout_dir=str(hout_dir),
                )
            probe_mock.assert_not_called()
            self.assertIs(seen["main_get_h"], orig_get_h)
            self.assertEqual(seen["cs_search"], 5)
            self.assertEqual(res["out_scales"], "yaqa")
            self.assertEqual(res["moe_affinity_eps"], 0.05)
            self.assertIsNone(res["hessian_stats"])
            self.assertIn("-mae", seen["argv"])
            self.assertNotIn("-mar", seen["argv"])
            # Auto-detected cal_rows/cal_cols from cal_data.safetensors header (no silent 2048 crop)
            self.assertIn("-cr", seen["argv"])
            self.assertIn("-cc", seen["argv"])

        # Explicit cal_rows/cal_cols passed through build_convert_argv in convert_exl3
        argv_cr = convert_exl3.build_convert_argv(
            "/hf",
            "/work",
            "/out",
            2.5,
            None,
            cal_data="/cal.safetensors",
            cal_rows=86,
            cal_cols=4096,
        )
        self.assertEqual(argv_cr[argv_cr.index("-cr") + 1], "86")
        self.assertEqual(argv_cr[argv_cr.index("-cc") + 1], "4096")

        # Read-only MTP snapshot metadata checks.
        with tempfile.TemporaryDirectory() as td:
            d_cfg = Path(td) / "cfg_match"
            d_cfg.mkdir()
            (d_cfg / "config.json").write_text(
                json.dumps(
                    {
                        "_commit_hash": "c93e56b887abcdef0123456789",
                        "text_config": {"num_nextn_predict_layers": 1},
                    }
                ),
                encoding="utf-8",
            )
            r_cfg = qwen4_pipeline.check_qwen4_mtp_snapshot(d_cfg)
            self.assertTrue(r_cfg["matches_1207_mtp"])
            self.assertTrue(r_cfg["has_mtp_config"])

            d_snap = Path(td) / "cache" / "snapshots" / "c93e56b8870000"
            d_snap.mkdir(parents=True)
            self.assertTrue(qwen4_pipeline.check_qwen4_mtp_snapshot(d_snap)["matches_1207_mtp"])

            d_old = Path(td) / "old"
            (d_old / ".git").mkdir(parents=True)
            (d_old / ".git" / "HEAD").write_text("deadbeef1234\n", encoding="utf-8")
            self.assertFalse(qwen4_pipeline.check_qwen4_mtp_snapshot(d_old)["matches_1207_mtp"])


class TestMultilengthCalDataAndLazyImports(unittest.TestCase):
    def test_build_multilength_cal_data_enforcement_and_sha256(self):
        docs_2k = [[i + 1, i + 2, i + 3, i + 4] for i in range(64)]
        docs_4k = [[i + 100] * 8 for i in range(22)]  # 22 / 86 = 0.2558 >= 0.25
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "cal_data.safetensors"
            # Reject < 64 2K rows
            with self.assertRaises(ValueError):
                calibrate.build_multilength_cal_data(
                    docs_2k[:63], docs_4k + [[1] * 8] * 8, out, col_2k=4, col_4k=8
                )
            # Reject < 25% 4K fraction (21 / 85 = 0.2471)
            with self.assertRaises(ValueError):
                calibrate.build_multilength_cal_data(docs_2k, docs_4k[:21], out, col_2k=4, col_4k=8)
            # Reject overlong doc
            with self.assertRaises(ValueError):
                calibrate.build_multilength_cal_data(
                    docs_2k[:-1] + [[1, 2, 3, 4, 5]], docs_4k, out, col_2k=4, col_4k=8
                )

            summary = calibrate.build_multilength_cal_data(
                docs_2k, docs_4k, out, col_2k=4, col_4k=8, pad_token_id=0
            )
            self.assertEqual(summary["n_2k"], 64)
            self.assertEqual(summary["n_4k"], 22)
            self.assertEqual(summary["n_total"], 86)
            self.assertGreaterEqual(summary["frac_4k"], 0.25)
            actual_sha = hashlib.sha256(out.read_bytes()).hexdigest()
            self.assertEqual(summary["sha256"], actual_sha)
            manifest = json.loads(Path(summary["manifest_path"]).read_text(encoding="utf-8"))
            self.assertEqual(manifest["sha256"], actual_sha)

            with safe_open(str(out), framework="pt", device="cpu") as sf:
                self.assertEqual(
                    set(sf.keys()), {"input_ids", "cal_data_2k", "cal_data_4k", "lengths"}
                )
                cal = sf.get_tensor("input_ids")
                c2 = sf.get_tensor("cal_data_2k")
                c4 = sf.get_tensor("cal_data_4k")
                self.assertEqual(tuple(cal.shape), (86, 8))
                self.assertEqual(tuple(c2.shape), (64, 4))
                self.assertEqual(tuple(c4.shape), (22, 8))
                self.assertTrue(torch.equal(cal[:64, :4], c2))
                self.assertTrue(torch.all(cal[:64, 4:] == 0).item())
                self.assertTrue(torch.equal(cal[64:, :], c4))

    def test_lazy_imports_no_torch_on_module_load(self):
        code = (
            "import sys; "
            "from hybrid_ptq.core import hout_diag, convert_exl3, calibrate; "
            "assert 'torch' not in sys.modules, 'torch eagerly imported'; "
            "assert 'safetensors' not in sys.modules, 'safetensors eagerly imported'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(Path(__file__).resolve().parents[2]),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)


if __name__ == "__main__":
    unittest.main()
