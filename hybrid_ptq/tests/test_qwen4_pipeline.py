"""CPU unit tests for the Qwen4 clean-Hessian store and conversion invariants."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

from hybrid_ptq.core import qwen4_pipeline as qp


class _FakeLinear:
    def __init__(self, key, in_features, out_features=4):
        self.key = key
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.device = torch.device("cpu")

    def init_H_data(self, init_tensor: bool):
        return {
            "H": torch.zeros(self.in_features, self.in_features),
            "packed": False,
            "n": self.in_features,
            "first_key": self.key,
            "count": 0,
            "finalized": False,
            "num_total": 0,
            "inf_nan": torch.zeros(2, dtype=torch.long),
            "device": self.device,
        }


class TestQwen4Pipeline(unittest.TestCase):
    def test_convert_arg_invariants(self):
        qp.validate_qwen4_convert_args(2.5, 6.0, 5.0, 16.0, 6.0, 8, "mul1")
        qp.validate_qwen4_convert_args(3.0, 8.0, 5.0, 16.0, 6.0, 8, "mul1")
        qp.validate_qwen4_convert_args(2.5, 6.0, 5.0, 16.0, 6.0, 6, "mul1")
        qp.validate_qwen4_convert_args(2.5, 6.0, 5.0, 16.0, 6.0, 4, "mul1")
        with self.assertRaises(ValueError):
            qp.validate_qwen4_convert_args(2.5, 5.0, 5.0, 16.0, 6.0, 8, "mul1")
        with self.assertRaises(ValueError):
            qp.validate_qwen4_convert_args(2.5, 6.0, 4.0, 16.0, 6.0, 8, "mul1")
        with self.assertRaises(ValueError):
            qp.validate_qwen4_convert_args(2.5, 6.0, 5.0, 8.0, 6.0, 8, "mul1")
        with self.assertRaises(ValueError):
            qp.validate_qwen4_convert_args(2.5, 6.0, 5.0, 16.0, 4.0, 8, "mul1")
        for bad_ngb in (0, 9, 4.5, float("nan"), True):
            with self.assertRaises(ValueError):
                qp.validate_qwen4_convert_args(2.5, 6.0, 5.0, 16.0, 6.0, bad_ngb, "mul1")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            qp.validate_qwen4_convert_args(2.5, 6.0, 5.0, 16.0, 6.0, 8, "mcg")

    def test_clean_hessian_loader_packed_shared_qmap_and_cache(self):
        torch.manual_seed(5)
        n = 136  # 3 blocks of 64 (non-multiple-of-64 + off-diagonal mirroring)
        H = torch.randn(n, n)
        H = (H + H.t()).float()
        # ExLlamaV3 v1.7.6 hessian_packed: 64x64 block-packed upper triangle.
        B = 64
        nb = -(-n // B)
        padded = torch.zeros((nb * B, nb * B), dtype=torch.float32)
        padded[:n, :n] = H
        fv = padded.view(nb, B, nb, B)
        blocks = []
        for bi in range(nb):
            for bj in range(bi, nb):
                # block (bi,bj) stored in row-major block order, matching pack()
                blocks.append(fv[bi, :, bj, :])
        packed = torch.stack(blocks).reshape(-1).contiguous()
        self.assertEqual(packed.numel(), (nb * (nb + 1) // 2) * B * B)
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            key_k = "model.language_model.layers.1.ple.key_proj"
            key_v = "model.language_model.layers.1.ple.value_proj"
            torch.save(
                {
                    "step": 0,
                    "module_key": "model.language_model.layers.1.ple",
                    "qmaps": {
                        "block.ple": {
                            "H_packed": packed,
                            "n": n,
                            "count": 2048,
                            "first_key": key_k,
                            "packed": True,
                        },
                    },
                    "linear_to_qmap": {key_k: "block.ple", key_v: "block.ple"},
                    "n_linears": 2,
                },
                str(td / "hess_000.pt"),
            )
            (td / "manifest.json").write_text(
                json.dumps(
                    {
                        "cal_rows": 1,
                        "modules": [
                            {
                                "step": 0,
                                "file": "hess_000.pt",
                                "linear_to_qmap": {key_k: "block.ple", key_v: "block.ple"},
                            }
                        ],
                        "linear_map": {key_k: "block.ple", key_v: "block.ple"},
                    }
                )
            )
            orig_calls = []

            def orig(args, linear, capture_H, state):
                orig_calls.append(linear.key)
                return {"orig": linear.key}, None

            loader = qp.Qwen4CleanHessianLoader(td, orig)
            hd_k, hout = loader.get_H_data({}, _FakeLinear(key_k, n), None, None)
            self.assertIsNone(hout)
            self.assertTrue(torch.allclose(hd_k["H"], H, atol=1e-6))
            self.assertEqual(hd_k["n"], n)
            self.assertFalse(hd_k["packed"])
            self.assertEqual(hd_k["count"], 2048)
            self.assertEqual(hd_k["num_total"], 2048)
            # second linear sharing the same qmap gets an isolated cloned H dict (B10)
            # while hitting the in-RAM CPU qmap cache with zero extra disk loads
            hd_v, _ = loader.get_H_data({}, _FakeLinear(key_v, n), None, None)
            self.assertIsNot(hd_v, hd_k)
            self.assertNotEqual(hd_v["H"].data_ptr(), hd_k["H"].data_ptr())
            self.assertTrue(torch.allclose(hd_v["H"], H, atol=1e-6))
            self.assertEqual(loader.stats["file_loads"], 1)
            self.assertEqual(loader.stats["cache_hits"], 1)
            # side models delegate to the stock uncalibrated path
            hd_mtp, _ = loader.get_H_data({}, _FakeLinear("mtp.fc_hidden", n), None, None)
            self.assertEqual(hd_mtp, {"orig": "mtp.fc_hidden"})
            self.assertEqual(orig_calls, ["mtp.fc_hidden"])
            # missing trunk linear fails loudly rather than silently going uncalibrated
            with self.assertRaises(KeyError):
                loader.get_H_data(
                    {}, _FakeLinear("model.language_model.layers.0.mlp.up_proj", n), None, None
                )
            with self.assertRaises(RuntimeError):
                loader.get_H_data({}, _FakeLinear(key_k, n), {}, object())

    def test_convert_exl3_invariants(self):
        from hybrid_ptq.core import convert_exl3 as ce

        ce.validate_invariants(6.0, 16.0, 5.0, "mul1")
        with self.assertRaises(ValueError):
            ce.validate_invariants(5.0, 16.0, 5.0, "mul1")
        with self.assertRaises(ValueError):
            ce.validate_invariants(6.0, 8.0, 5.0, "mul1")
        with self.assertRaises(ValueError):
            ce.validate_invariants(6.0, 16.0, 4.0, "mul1")
        with self.assertRaises(ValueError):
            ce.validate_invariants(6.0, 16.0, 5.0, "mcg")

    def test_qwen4_routed_experts_freeze_flag(self):
        import torch.nn as nn

        from hybrid_ptq.core.qwen4_onq import Qwen4RoutedExpertsEXL3

        def _make_bank(freeze: bool):
            gates = nn.ModuleList([nn.Linear(4, 6, bias=False) for _ in range(2)])
            ups = nn.ModuleList([nn.Linear(4, 6, bias=False) for _ in range(2)])
            downs = nn.ModuleList([nn.Linear(6, 4, bias=False) for _ in range(2)])
            return Qwen4RoutedExpertsEXL3(
                gates, ups, downs, top_k=1, hidden_size=4, intermediate_size=6, freeze=freeze
            )

        x = torch.randn(3, 4, requires_grad=True)
        idx = torch.tensor([[0], [1], [0]], dtype=torch.long)
        w = torch.ones((3, 1), dtype=torch.float32, requires_grad=True)

        frozen = _make_bank(freeze=True)
        y_frozen = frozen(x, idx, w)
        # B4 fix (v1.1.0 Goal 3): frozen routed experts preserve input & routing gradients.
        self.assertTrue(y_frozen.requires_grad)
        y_frozen.sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertIsNotNone(w.grad)
        self.assertIsNone(frozen.gates[0].weight.grad)
        self.assertIsNone(frozen.svh_gate.grad)

        x2 = torch.randn(3, 4, requires_grad=True)
        w2 = torch.ones((3, 1), dtype=torch.float32, requires_grad=True)
        unfrozen = _make_bank(freeze=False)
        y_unfrozen = unfrozen(x2, idx, w2)
        self.assertTrue(y_unfrozen.requires_grad)
        y_unfrozen.sum().backward()
        self.assertIsNotNone(unfrozen.svh_gate.grad)
        self.assertIsNotNone(unfrozen.svh_up.grad)
        self.assertIsNotNone(unfrozen.svh_down.grad)

    def test_cli_dispatch_and_unknown_command(self):
        from hybrid_ptq import cli

        self.assertEqual(cli.main(["--help"]), 0)
        self.assertEqual(cli.main(["calibrate", "--help"]), 0)
        self.assertEqual(cli.main(["nonexistent-subcommand"]), 2)


if __name__ == "__main__":
    unittest.main()
