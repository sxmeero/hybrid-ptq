"""CPU unit tests for v1.0.1 security, numerical, and silent-failure hardening."""

from __future__ import annotations

import argparse
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import torch
from safetensors.torch import save_file

from hybrid_ptq.core import (
    accept_gate,
    convert_exl3,
    eval_suite,
    export_stock,
    onq_trainer,
    qwen4_onq,
)


class TestStreamTmpCleanup(unittest.TestCase):
    def test_stream_tmp_preserves_preexisting_sentinel_on_success_and_error(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stream_tmp = root / "user_tmp"
            stream_tmp.mkdir()
            sentinel = stream_tmp / "keep_me.txt"
            sentinel.write_text("user sentinel data", encoding="utf-8")
            work_dir = root / "work"
            out_dir = root / "out"
            out_dir.mkdir()

            seen_dirs: list[str] = []

            class FakeLoader:
                def __init__(self, repo, prefix, tmp_dir):
                    seen_dirs.append(tmp_dir)
                    Path(tmp_dir, "downloaded.bin").write_bytes(b"123")
                    self.n_files = 1
                    self.bytes_downloaded = 3
                    self.peak_cache_files = 1
                    self.peak_cache_bytes = 3

                def get_H_data(self, *a, **kw):
                    return {}

            def make_fake_cm(should_fail: bool):
                parser = argparse.ArgumentParser()
                parser.add_argument("-i")
                parser.add_argument("-w")
                parser.add_argument("-o")
                parser.add_argument("-b", type=float)
                parser.add_argument("-hb", type=float)
                parser.add_argument("-eb", type=float)
                parser.add_argument("-mb", type=float)
                parser.add_argument("-cb")
                parser.add_argument("-d", type=int)

                cm = types.SimpleNamespace(
                    parser=parser,
                    get_H_data=lambda *a, **kw: None,
                    prepare=lambda args: (args, {}, True, None),
                    main=(
                        (lambda _a, _s: (_ for _ in ()).throw(RuntimeError("boom")))
                        if should_fail
                        else (lambda _a, _s: None)
                    ),
                )
                return cm

            for should_fail in (False, True):
                fake_exl3 = types.ModuleType("exllamav3")
                fake_conv = types.ModuleType("exllamav3.conversion")
                fake_cm = make_fake_cm(should_fail=should_fail)
                fake_conv.convert_model = fake_cm
                fake_exl3.conversion = fake_conv
                old = {
                    k: sys.modules.get(k)
                    for k in (
                        "exllamav3",
                        "exllamav3.conversion",
                        "exllamav3.conversion.convert_model",
                    )
                }
                sys.modules["exllamav3"] = fake_exl3
                sys.modules["exllamav3.conversion"] = fake_conv
                sys.modules["exllamav3.conversion.convert_model"] = fake_cm
                try:
                    with (
                        mock.patch.object(
                            convert_exl3.calibrate, "StreamingHessianLoader", FakeLoader
                        ),
                        mock.patch.object(
                            convert_exl3,
                            "analyze_exl3",
                            return_value={"resident_gb_excl_mtp_host_embed": 1.0},
                        ),
                    ):
                        if should_fail:
                            with self.assertRaisesRegex(RuntimeError, "boom"):
                                convert_exl3.streamed_convert(
                                    hf_dir="hf",
                                    work_dir=str(work_dir),
                                    out_dir=str(out_dir),
                                    bits=2.5,
                                    stream_tmp=str(stream_tmp),
                                )
                        else:
                            res = convert_exl3.streamed_convert(
                                hf_dir="hf",
                                work_dir=str(work_dir),
                                out_dir=str(out_dir),
                                bits=2.5,
                                stream_tmp=str(stream_tmp),
                            )
                            self.assertEqual(res["bits"], 2.5)
                finally:
                    for k, v in old.items():
                        if v is None:
                            sys.modules.pop(k, None)
                        else:
                            sys.modules[k] = v

                # Pre-existing user file and parent directory must survive; run subdir removed.
                self.assertTrue(sentinel.is_file())
                self.assertEqual(sentinel.read_text(encoding="utf-8"), "user sentinel data")
                run_tmp = Path(seen_dirs[-1])
                self.assertEqual(run_tmp.parent, stream_tmp)
                self.assertTrue(run_tmp.name.startswith("hybrid_ptq_stream_"))
                self.assertFalse(run_tmp.exists())
                self.assertTrue(torch.is_grad_enabled())


class TestWeightsOnlyTrue(unittest.TestCase):
    def test_payload_roundtrip_with_weights_only_true(self):
        payload = {
            "input_ids": torch.tensor([1, 2, 3, 4], dtype=torch.int64),
            "gen_mask": torch.tensor([0, 1, 1, 0], dtype=torch.uint8),
            "seg_lens": [2, 2],
            "seg_domains": ["code", "math"],
            "nested": {
                "svh": {"layer.0": torch.tensor([1.0, 2.0], dtype=torch.float32)},
                "step": 48,
                "alpha": 0.75,
                "packed": True,
            },
        }
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "payload.pt"
            torch.save(payload, p)
            loaded = torch.load(p, map_location="cpu", weights_only=True)
        self.assertTrue(torch.equal(loaded["input_ids"], payload["input_ids"]))
        self.assertTrue(torch.equal(loaded["gen_mask"], payload["gen_mask"]))
        self.assertEqual(loaded["seg_lens"], [2, 2])
        self.assertEqual(loaded["seg_domains"], ["code", "math"])
        self.assertEqual(loaded["nested"]["step"], 48)
        self.assertAlmostEqual(loaded["nested"]["alpha"], 0.75)
        self.assertTrue(
            torch.equal(loaded["nested"]["svh"]["layer.0"], payload["nested"]["svh"]["layer.0"])
        )

    def test_no_weights_only_false_anywhere_in_package(self):
        pkg_root = Path(__file__).resolve().parents[1]
        this_file = Path(__file__).resolve()
        offenders = []
        for py in pkg_root.rglob("*.py"):
            if py.resolve() == this_file:
                continue
            txt = py.read_text(encoding="utf-8")
            if "weights_only=False" in txt:
                offenders.append(str(py.relative_to(pkg_root)))
        self.assertEqual(offenders, [], f"weights_only=False found in: {offenders}")


class TestNonFiniteStepGuard(unittest.TestCase):
    def test_guarded_optimizer_step_skips_nan_grad_and_inf_loss(self):
        p1 = torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32))
        p2 = torch.nn.Parameter(torch.tensor([-0.5, 0.25], dtype=torch.float32))
        opt = torch.optim.AdamW([p1, p2], lr=0.1)

        # Case 1: NaN gradient injected on p1 -> must skip opt.step(), params stay finite/unchanged
        orig1, orig2 = p1.detach().clone(), p2.detach().clone()
        p1.grad = torch.tensor([0.1, float("nan"), 0.2], dtype=torch.float32)
        p2.grad = torch.tensor([0.1, -0.1], dtype=torch.float32)
        _gn, stepped = onq_trainer.guarded_optimizer_step(opt, [p1, p2], 0.5, loss_value=0.25)
        self.assertFalse(stepped)
        self.assertTrue(torch.isfinite(p1).all().item())
        self.assertTrue(torch.isfinite(p2).all().item())
        self.assertTrue(torch.equal(p1.detach(), orig1))
        self.assertTrue(torch.equal(p2.detach(), orig2))
        self.assertIsNone(p1.grad)
        self.assertIsNone(p2.grad)

        # Case 2: Non-finite loss with finite grads -> must skip opt.step()
        p1.grad = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32)
        p2.grad = torch.tensor([0.1, 0.1], dtype=torch.float32)
        _gn, stepped = onq_trainer.guarded_optimizer_step(
            opt, [p1, p2], 0.5, loss_value=float("inf")
        )
        self.assertFalse(stepped)
        self.assertTrue(torch.equal(p1.detach(), orig1))
        self.assertTrue(torch.equal(p2.detach(), orig2))

        # Case 3: Finite loss and finite grads -> steps cleanly
        p1.grad = torch.tensor([0.2, -0.2, 0.1], dtype=torch.float32)
        p2.grad = torch.tensor([-0.1, 0.2], dtype=torch.float32)
        gn, stepped = onq_trainer.guarded_optimizer_step(opt, [p1, p2], 0.5, loss_value=0.25)
        self.assertTrue(stepped)
        self.assertTrue(torch.isfinite(torch.tensor(gn)).item())
        self.assertTrue(torch.isfinite(p1).all().item())
        self.assertTrue(torch.isfinite(p2).all().item())
        self.assertFalse(torch.equal(p1.detach(), orig1))


class TestSilentFailureGuards(unittest.TestCase):
    def _make_src(self, td: Path) -> tuple[Path, str]:
        src = td / "src"
        src.mkdir()
        base = "model.language_model.layers.0.mlp.up_proj"
        save_file(
            {
                base + ".suh": torch.tensor([1.0, 2.0], dtype=torch.float16),
                base + ".svh": torch.tensor([1.0, 1.0], dtype=torch.float16),
                base + ".trellis": torch.zeros(4, dtype=torch.uint16),
                "model.language_model.layers.0.input_layernorm.weight": torch.ones(
                    2, dtype=torch.float16
                ),
            },
            str(src / "model.safetensors"),
        )
        return src, base

    def test_export_patched_model_rejects_nonfinite_and_cleans_out_dir(self):
        with tempfile.TemporaryDirectory() as td:
            src, base = self._make_src(Path(td))

            class BadSvhMod:
                svh = torch.nn.Parameter(torch.tensor([1.0, float("nan")]))
                suh_mult = torch.nn.Parameter(torch.tensor([1.0, 1.0]))

            out1 = Path(td) / "out_nan_svh"
            with self.assertRaisesRegex(ValueError, "non-finite"):
                export_stock.export_patched_model(src, out1, {base: BadSvhMod()}, {})
            self.assertFalse(out1.exists())

            class BadNorm:
                weight = torch.nn.Parameter(torch.tensor([float("inf"), 1.0]))

            out2 = Path(td) / "out_inf_norm"
            with self.assertRaisesRegex(ValueError, "non-finite"):
                export_stock.export_patched_model(
                    src,
                    out2,
                    {},
                    {"model.language_model.layers.0.input_layernorm.weight": BadNorm()},
                )
            self.assertFalse(out2.exists())

    def test_export_patched_model_rejects_zero_patched_or_missing_keys(self):
        with tempfile.TemporaryDirectory() as td:
            src, _base = self._make_src(Path(td))

            class FakeMod:
                svh = torch.nn.Parameter(torch.tensor([1.0, 1.0]))
                suh_mult = torch.nn.Parameter(torch.tensor([1.0, 1.0]))

            out = Path(td) / "out_missing"
            with self.assertRaisesRegex(ValueError, "missing"):
                export_stock.export_patched_model(
                    src, out, {"model.language_model.layers.99.mlp.up_proj": FakeMod()}, {}
                )
            self.assertFalse(out.exists())

    def test_analyze_exl3_raises_on_empty_dir(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                export_stock.analyze_exl3(td)

    def test_eval_ppl_and_eval_ppl_hf_raise_on_zero_tokens(self):
        with tempfile.TemporaryDirectory() as td:
            ed = Path(td)
            (ed / "wt2_eval.txt").write_text("short text", encoding="utf-8")
            (ed / "code_eval.txt").write_text("x = 1", encoding="utf-8")

            def fake_tok(text, return_tensors="pt", add_special_tokens=False):
                return {"input_ids": torch.tensor([[1, 2, 3, 4]], dtype=torch.long)}

            class DummyModel:
                def forward(self, *a, **kw):
                    raise AssertionError("should not run forward on too-short text")

            with self.assertRaisesRegex(ValueError, "scored 0 tokens"):
                eval_suite.eval_ppl(
                    DummyModel(), fake_tok, ed, n_chunks=16, chunk_len=1024, first=512, device="cpu"
                )

            class FakeAutoTok:
                @staticmethod
                def from_pretrained(_dir, **_kw):
                    return fake_tok

            class FakeAutoModel:
                @staticmethod
                def from_pretrained(_dir, **_kw):
                    return types.SimpleNamespace(eval=lambda: DummyModel())

            fake_tf = types.ModuleType("transformers")
            fake_tf.AutoTokenizer = FakeAutoTok
            fake_tf.AutoModelForCausalLM = FakeAutoModel
            old_tf = sys.modules.get("transformers")
            sys.modules["transformers"] = fake_tf
            try:
                with self.assertRaisesRegex(ValueError, "scored 0 tokens"):
                    eval_suite.eval_ppl_hf("hf", ed, n_chunks=1, chunk_len=1024, first=512)
            finally:
                if old_tf is None:
                    sys.modules.pop("transformers", None)
                else:
                    sys.modules["transformers"] = old_tf


class TestAcceptGateMinRelDrop(unittest.TestCase):
    def test_min_rel_drop_rejects_tiny_noise_and_passes_real_gain(self):
        before = {
            "pooled": {"mean": 0.1000, "p99_9": 2.0, "max": 4.0, "top1": 0.90},
            "domains": {"code": {"mean": 0.1000}, "math": {"mean": 0.1000}},
        }
        tiny_drop = {
            "pooled": {"mean": 0.0999, "p99_9": 2.0, "max": 4.0, "top1": 0.90},
            "domains": {"code": {"mean": 0.0999}, "math": {"mean": 0.0999}},
        }
        real_drop = {
            "pooled": {"mean": 0.0990, "p99_9": 2.0, "max": 4.0, "top1": 0.90},
            "domains": {"code": {"mean": 0.0990}, "math": {"mean": 0.0990}},
        }
        # Default min_rel_drop=0.0 stays backward-compatible
        self.assertTrue(accept_gate.strict_gate(before, tiny_drop)["passed"])
        # With min_rel_drop=0.005 (0.5%), 0.1% noise drop is rejected
        g_tiny = accept_gate.strict_gate(before, tiny_drop, min_rel_drop=0.005)
        self.assertFalse(g_tiny["passed"])
        self.assertFalse(g_tiny["checks"]["mean_ok"])
        self.assertAlmostEqual(g_tiny["min_rel_drop"], 0.005)
        # 1.0% drop passes
        g_real = accept_gate.strict_gate(before, real_drop, min_rel_drop=0.005)
        self.assertTrue(g_real["passed"])
        self.assertTrue(g_real["checks"]["mean_ok"])

    def test_cli_exposes_gate_min_rel_drop_on_both_trainers(self):
        captured = {}
        with mock.patch.object(
            onq_trainer,
            "run_recovery",
            side_effect=lambda a: captured.update(a27=a) or {"exported": False},
        ):
            rc = onq_trainer.main(
                [
                    "--hf-dir",
                    "h",
                    "--exl3-dir",
                    "e",
                    "--work-dir",
                    "w",
                    "--calib-train",
                    "t",
                    "--calib-eval",
                    "v",
                    "--rollout-targets",
                    "r",
                    "--gate-min-rel-drop",
                    "0.005",
                    "--no-export",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertAlmostEqual(captured["a27"].gate_min_rel_drop, 0.005)

        with mock.patch.object(
            qwen4_onq,
            "run_recovery_qwen4",
            side_effect=lambda a: captured.update(aq4=a) or {"exported": False},
        ):
            rc = qwen4_onq.main(
                [
                    "--hf-dir",
                    "h",
                    "--exl3-dir",
                    "e",
                    "--work-dir",
                    "w",
                    "--calib-train",
                    "t",
                    "--calib-eval",
                    "v",
                    "--gate-min-rel-drop",
                    "0.005",
                    "--no-export",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertAlmostEqual(captured["aq4"].gate_min_rel_drop, 0.005)


if __name__ == "__main__":
    unittest.main()
