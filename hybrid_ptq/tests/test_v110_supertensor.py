"""CPU unit tests for v1.1.0 SuperTensor vram_compiler v2."""

from __future__ import annotations

import copy
import json
import math
import tempfile
import time
import unittest
from pathlib import Path

from hybrid_ptq.adapters import get_adapter, load_prior
from hybrid_ptq.adapters.base import ModelSpec, TensorInfo
from hybrid_ptq.adapters.qwen3_hybrid import Qwen3HybridAdapter, build_qwen38_27b_spec
from hybrid_ptq.adapters.qwen4_moe import Qwen4MoeAdapter, build_qwen4_35b_spec
from hybrid_ptq.core import vram_compiler as vc

PRIORS_DIR = Path(__file__).resolve().parents[1] / "priors"
QWEN3_PRIOR_PATH = PRIORS_DIR / "qwen3_hybrid.json"
QWEN4_PRIOR_PATH = PRIORS_DIR / "qwen4_moe.json"


class TestSuperTensorGroupingAndQwen4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.q4_spec = build_qwen4_35b_spec()
        cls.q4_adapter = Qwen4MoeAdapter()
        cls.q4_prior = load_prior(QWEN4_PRIOR_PATH)
        cls.q3_spec = build_qwen38_27b_spec()
        cls.q3_adapter = Qwen3HybridAdapter()
        cls.q3_prior = load_prior(QWEN3_PRIOR_PATH)

    def test_qwen4_supertensor_zero_mixed_layers_across_budgets(self):
        # Even with adversarial distinct proxy errors on every single expert projection,
        # SuperTensor grouping keeps 0/40 mixed MoE layers and 0 tie mismatches.
        proxy = {}
        for i, t in enumerate(self.q4_spec.trunk()):
            if t.name.endswith(".gate_proj"):
                err = 0.004 + 1e-6 * (i % 127)
            elif t.name.endswith(".up_proj"):
                err = 0.045 + 1e-6 * (i % 97)
            else:
                err = 0.020 + 1e-6 * (i % 256)
            proxy[t.name] = {"k": 2.5, "err": err}

        groups = self.q4_adapter.super_tensor_groups(self.q4_spec, self.q4_prior)
        by_layer: dict[int | None, int] = {}
        for g in groups:
            by_layer[g.layer] = by_layer.get(g.layer, 0) + 1
        self.assertLessEqual(max(by_layer.values()), 12)

        for budget in (11.8, 12.0, 16.0, 24.0):
            t0 = time.perf_counter()
            res = vc.compile_allocation(
                self.q4_spec,
                self.q4_prior,
                resident_budget_gb=budget,
                proxy_errors=proxy,
                adapter=self.q4_adapter,
            )
            dt = time.perf_counter() - t0
            self.assertLess(dt, 3.0, f"budget={budget} took {dt:.3f}s")
            a = res["allocation"]
            self.assertLessEqual(a["predicted_resident_gb"], budget)
            self.assertEqual(a["objective_mode"], "additive")

            ss = a["super_tensor_summary"]
            self.assertEqual(ss["mixed_moe_layers"], 0, f"budget={budget}")
            self.assertEqual(ss["gate_up_mismatches"], 0, f"budget={budget}")
            self.assertEqual(ss["kv_mismatches"], 0, f"budget={budget}")
            self.assertEqual(ss["ple_kv_mismatches"], 0, f"budget={budget}")
            self.assertLessEqual(ss["max_groups_per_layer"], 12, f"budget={budget}")

            # Verify directly over choices as well.
            ch = res["choices"]
            for li in range(self.q4_spec.n_layers):
                gu_vals = {
                    ch[t.name]
                    for t in self.q4_spec.trunk()
                    if t.layer == li
                    and t.role == "moe_expert"
                    and t.name.endswith((".gate_proj", ".up_proj"))
                }
                down_vals = {
                    ch[t.name]
                    for t in self.q4_spec.trunk()
                    if t.layer == li and t.role == "moe_expert" and t.name.endswith(".down_proj")
                }
                self.assertEqual(len(gu_vals), 1, f"budget={budget} layer={li} gu={gu_vals}")
                self.assertEqual(len(down_vals), 1, f"budget={budget} layer={li} down={down_vals}")

            # Early-layer GDN protection: layers 0..3 GDN roles >= 4.0 bpw.
            for t in self.q4_spec.trunk():
                if (
                    t.layer is not None
                    and t.layer <= 3
                    and t.role in ("ssm_in", "ssm_gate", "ssm_out")
                ):
                    self.assertGreaterEqual(ch[t.name], 4.0, f"budget={budget} {t.name}")

    def test_gateless_relu2_moe_groups_up_and_down(self):
        tensors = []
        for e in range(4):
            tensors.append(
                TensorInfo(
                    name=f"model.language_model.layers.0.mlp.experts.{e}.up_proj",
                    shape=(64, 64),
                    layer=0,
                    role="moe_expert",
                )
            )
            tensors.append(
                TensorInfo(
                    name=f"model.language_model.layers.0.mlp.experts.{e}.down_proj",
                    shape=(64, 64),
                    layer=0,
                    role="moe_expert",
                )
            )
        spec = ModelSpec(
            family="qwen4_moe",
            model_name="synthetic-relu2",
            n_layers=1,
            hidden_size=64,
            tensors=tensors,
        )
        groups = self.q4_adapter.super_tensor_groups(
            spec, {"uniform_per_layer_roles": ["moe_expert"]}
        )
        self.assertEqual(len(groups), 2)
        gids = {g.group_id: g for g in groups}
        self.assertIn("layer_0.moe_expert.up", gids)
        self.assertIn("layer_0.moe_expert.down", gids)
        self.assertEqual(len(gids["layer_0.moe_expert.up"].members), 4)
        self.assertEqual(gids["layer_0.moe_expert.up"].tie_reason, "moe_uniform_up")
        self.assertEqual(len(gids["layer_0.moe_expert.down"].members), 4)

    def test_qwen3_dense_mlp_tying_opt_in_and_844_exact(self):
        # Default prior keeps dense MLP untied and exact 8.4378 GB.
        self.assertFalse(self.q3_prior.get("tie_dense_mlp_gate_up", False))
        self.assertNotIn("early_layer_min_bits", self.q3_prior["floors"])
        self.assertEqual(self.q3_prior["byte_model"]["overhead_mode"], "analytic_suh_svh")
        r_default = vc.compile_allocation(
            self.q3_spec, self.q3_prior, resident_budget_gb=8.44, adapter=self.q3_adapter
        )
        self.assertAlmostEqual(r_default["allocation"]["predicted_resident_gb"], 8.4378, places=4)
        self.assertEqual(r_default["allocation"]["super_tensor_summary"]["kv_mismatches"], 0)
        for t in self.q3_spec.trunk():
            self.assertIn(r_default["choices"][t.name], (2.0, 2.5))

        # Opt-in tying locks every dense MLP gate_proj == up_proj.
        p_tied = copy.deepcopy(self.q3_prior)
        p_tied["tie_dense_mlp_gate_up"] = True
        r_tied = vc.compile_allocation(
            self.q3_spec, p_tied, resident_budget_gb=8.44, adapter=self.q3_adapter
        )
        self.assertEqual(r_tied["allocation"]["super_tensor_summary"]["gate_up_mismatches"], 0)
        ch = r_tied["choices"]
        for li in range(self.q3_spec.n_layers):
            g = f"model.language_model.layers.{li}.mlp.gate_proj"
            u = f"model.language_model.layers.{li}.mlp.up_proj"
            self.assertEqual(ch[g], ch[u], f"layer {li}")


class TestTilePaddingAndBitrates(unittest.TestCase):
    def test_padded_exl3_data_bytes_exact(self):
        # Multiples of 16: exact.
        self.assertEqual(vc.padded_exl3_data_bytes((512, 2048), 2.5), 512 * 2048 * 2.5 // 8)
        self.assertEqual(vc.padded_exl3_data_bytes((248320, 5120), 6.0), 248320 * 5120 * 6 // 8)
        # Non-multiples of 16: (100, 200) -> (112, 208).
        self.assertEqual(vc.padded_exl3_data_bytes((100, 200), 4.0), (112 * 208 * 4) // 8)
        self.assertEqual(
            vc.padded_exl3_data_bytes((100, 200), 1.5), int(round(112 * 208 * 1.5 / 8))
        )
        # TensorSpec.data_bytes uses 16x16 padding when shape is attached.
        ts = vc.TensorSpec(
            name="x",
            params=100 * 200,
            role="mlp_down",
            layer=0,
            depth_u=0.0,
            options=[],
            shape=(100, 200),
        )
        self.assertEqual(ts.data_bytes(4.0), (112 * 208 * 4) // 8)
        # Invalid inputs rejected.
        with self.assertRaises(ValueError):
            vc.padded_exl3_data_bytes((-1, 16), 2.5)
        with self.assertRaises(ValueError):
            vc.padded_exl3_data_bytes((16, 16), 0.0)

    def test_15_bpw_moe_only(self):
        q3_prior = load_prior(QWEN3_PRIOR_PATH)
        q4_prior = load_prior(QWEN4_PRIOR_PATH)
        self.assertIn(1.5, vc.ALLOWED_BITRATES)
        self.assertNotIn(1.5, q3_prior["allowed_bits_mid"])
        self.assertNotIn(1.5, q3_prior["allowed_bits"])
        self.assertIn(1.5, q4_prior["allowed_bits"])
        self.assertIn(1.5, q4_prior["allowed_bits_mid"])

        # Tight Qwen4 budget (min resident ~8.606 GB) forces genuine 1.5 bpw on routed experts.
        q4_spec = build_qwen4_35b_spec()
        q4_ad = Qwen4MoeAdapter()
        res = vc.compile_allocation(q4_spec, q4_prior, resident_budget_gb=8.8, adapter=q4_ad)
        self.assertLessEqual(res["allocation"]["predicted_resident_gb"], 8.8)
        self.assertIn("1.5", res["allocation"]["histogram"])
        self.assertTrue(any(v == 1.5 for v in res["choices"].values()))


class TestDistortionCurveSensitivityAndHeadAuto(unittest.TestCase):
    def test_trellis_mse_ratio_curve_and_validation(self):
        self.assertAlmostEqual(vc.trellis_mse_ratio(2.5), 1.0, places=9)
        rates = list(vc.ALLOWED_BITRATES)
        vals = [vc.trellis_mse_ratio(k) for k in rates]
        for a, b in zip(vals, vals[1:], strict=False):
            self.assertGreater(a, b)
        # Sharper blowup below 2.5 and flatter tail above 5.0 than naive 4^(-dK).
        self.assertGreater(vc.trellis_mse_ratio(1.5), 4.0)
        self.assertGreater(vc.trellis_mse_ratio(2.0), 2.0)
        self.assertGreater(vc.trellis_mse_ratio(6.0), 2.0 ** (-2.0 * (6.0 - 2.5)))
        self.assertGreater(vc.trellis_mse_ratio(8.0), 2.0 ** (-2.0 * (8.0 - 2.5)))
        # Log-linear interpolation between knots.
        interp = vc.trellis_mse_ratio(2.25)
        expected = math.sqrt(vc.trellis_mse_ratio(2.0) * vc.trellis_mse_ratio(2.5))
        self.assertAlmostEqual(interp, expected, places=9)

        # Custom override & schema validation (including legacy negative decay_gamma rejection).
        base = load_prior(QWEN4_PRIOR_PATH)
        bad_gamma = copy.deepcopy(base)
        bad_gamma["proxy_error_prior"]["decay_gamma"] = -0.5
        with self.assertRaises(ValueError):
            vc.validate_prior(bad_gamma)

        bad_tmr = copy.deepcopy(base)
        bad_tmr["proxy_error_prior"]["trellis_mse_ratio"]["2.0"] = 0.5
        with self.assertRaises(ValueError):
            vc.validate_prior(bad_tmr)

    def test_sensitivity_file_import_and_dp_weighting(self):
        spec = build_qwen38_27b_spec()
        adapter = get_adapter(name="qwen3_hybrid")
        prior = load_prior(QWEN3_PRIOR_PATH)
        # Pick two middle-layer GDN ssm_in tensors (layer 31 is full attention).
        target = "model.language_model.layers.30.linear_attn.in_proj_qkv"
        other = "model.language_model.layers.32.linear_attn.in_proj_qkv"
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "sens.json"
            sp.write_text(
                json.dumps(
                    {
                        "sensitivities": {
                            target: 1000.0,
                            other: 0.001,
                        }
                    }
                ),
                encoding="utf-8",
            )
            sens = vc.load_sensitivity_file(sp, adapter=adapter)
            res = vc.compile_allocation(
                spec, prior, resident_budget_gb=8.44, adapter=adapter, sensitivity=sens
            )
            self.assertEqual(res["allocation"]["sensitivity_source"], "measured")
            self.assertEqual(res["choices"][target], 2.5)
            self.assertEqual(res["choices"][other], 2.0)

            # Curve form {key: {k: kld}} also loads and executes cleanly.
            cp = Path(td) / "sens_curve.json"
            cp.write_text(
                json.dumps({target: {"2.0": 5.0, "2.5": 0.01}, other: {"2.0": 1e-5, "2.5": 9e-6}}),
                encoding="utf-8",
            )
            sens_c = vc.load_sensitivity_file(cp, adapter=adapter)
            res_c = vc.compile_allocation(
                spec, prior, resident_budget_gb=8.44, adapter=adapter, sensitivity=sens_c
            )
            self.assertEqual(res_c["choices"][target], 2.5)
            self.assertEqual(res_c["choices"][other], 2.0)

    def test_head_bits_auto_dp_and_proxy_include_head(self):
        log = (
            "-- Quantized: model.language_model.layers.0.mlp.up_proj   bpw: 2.50  proxy_err: 0.008  o.\n"
            "-- Quantized: lm_head   bpw: 6.00  proxy_err: 0.0012  o.\n"
        )
        ad = Qwen3HybridAdapter()
        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "c.log"
            lp.write_text(log, encoding="utf-8")
            self.assertNotIn("lm_head", vc.parse_proxy_log(lp, adapter=ad))
            with_head = vc.parse_proxy_log(lp, adapter=ad, include_head=True)
            self.assertIn("lm_head", with_head)
            self.assertAlmostEqual(with_head["lm_head"]["err"], 0.0012)

        q4_spec = build_qwen4_35b_spec()
        q4_ad = Qwen4MoeAdapter()
        q4_prior = load_prior(QWEN4_PRIOR_PATH)

        # With default floor + head_bits='auto', DP chooses between 6.0 and 8.0.
        r_hi = vc.compile_allocation(
            q4_spec, q4_prior, resident_budget_gb=14.0, adapter=q4_ad, head_bits="auto"
        )
        self.assertTrue(r_hi["allocation"]["invariants"]["lm_head_auto_dp"])
        self.assertEqual(r_hi["allocation"]["floors"]["head_target_bits"], "auto")
        self.assertIn(r_hi["choices"]["lm_head"], (6.0, 8.0))

        # With allow_below_floor=True and head_bits='auto', DP may pick from {4.0, 5.0, 6.0, 8.0}.
        r_lo = vc.compile_allocation(
            q4_spec,
            q4_prior,
            resident_budget_gb=10.5,
            adapter=q4_ad,
            head_bits="auto",
            allow_below_floor=True,
        )
        self.assertIn(r_lo["choices"]["lm_head"], (4.0, 5.0, 6.0, 8.0))

        # CLI accepts --head-bits auto.
        with tempfile.TemporaryDirectory() as td:
            r_out = Path(td) / "r.yaml"
            j_out = Path(td) / "a.json"
            rc = vc.main(
                [
                    "--geometry-27b",
                    "--resident-budget-gb",
                    "12.0",
                    "--head-bits",
                    "auto",
                    "--out-recipe",
                    str(r_out),
                    "--out-json",
                    str(j_out),
                ]
            )
            self.assertEqual(rc, 0)
            alloc = json.loads(j_out.read_text(encoding="utf-8"))
            self.assertTrue(alloc["invariants"]["lm_head_auto_dp"])
            self.assertIn(alloc["head_bits_for_convert"], (6.0, 8.0))


class TestPeakVramAlignmentCrossingsAndWideFrontier(unittest.TestCase):
    def test_parametric_peak_vram_rejects_10_6gb_on_12gb_windows(self):
        q4_spec = build_qwen4_35b_spec()
        pred_win = vc.predict_peak_vram_gib(
            resident_bytes=int(10.6e9),
            spec=q4_spec,
            kv_bits=4,
            context_len=8192,
            has_ple_disk=True,
            os_platform="windows_wddm",
        )
        self.assertFalse(pred_win["fits_12gb_windows"])
        self.assertGreater(pred_win["windows_wddm_gib"], 12.0)
        self.assertGreater(pred_win["windows_wddm_gib"], pred_win["linux_gib"])
        self.assertTrue(pred_win["fits_16gb_linux"])
        self.assertTrue(pred_win["fits_24gb_linux"])

        pred_lin = vc.predict_peak_vram_gib(
            resident_bytes=int(10.6e9),
            spec=q4_spec,
            kv_bits=4,
            context_len=8192,
            has_ple_disk=True,
            os_platform="linux",
        )
        self.assertEqual(pred_lin["selected_peak_gib"], pred_lin["linux_gib"])
        with self.assertRaises(ValueError):
            vc.predict_peak_vram_gib(1000, q4_spec, os_platform="plan9")
        with self.assertRaises(ValueError):
            vc.predict_peak_vram_gib(1000, q4_spec, kv_bits=3)

    def test_shared_expert_alignment_warning_and_int8_prefill_crossing(self):
        tensors = [
            TensorInfo(
                name="model.language_model.layers.0.mlp.shared_expert.gate_proj",
                shape=(192, 256),  # 192 % 128 != 0 -> warning
                layer=0,
                role="moe_shared",
            ),
            TensorInfo(
                name="model.language_model.layers.0.mlp.shared_expert.up_proj",
                shape=(192, 256),
                layer=0,
                role="moe_shared",
            ),
            TensorInfo(
                name="model.language_model.layers.0.mlp.shared_expert.down_proj",
                shape=(256, 192),
                layer=0,
                role="moe_shared",
            ),
            TensorInfo(
                name="lm_head",
                shape=(256, 256),
                layer=None,
                role="vocab_out",
                is_head=True,
            ),
        ]
        spec = ModelSpec(
            family="qwen4_moe",
            model_name="synthetic-align",
            n_layers=1,
            hidden_size=256,
            tensors=tensors,
        )
        prior = load_prior(QWEN4_PRIOR_PATH)
        prior["edge_layers"] = 0
        # Generous budget pushes moe_shared from allowed [4, 5, 6] to 6.0 -> crosses K=5.
        res = vc.compile_allocation(spec, prior, resident_budget_gb=1.0, adapter=Qwen4MoeAdapter())
        a = res["allocation"]
        self.assertEqual(a["exl3_int8_prefill_max_k"], 5)
        self.assertGreaterEqual(len(a["alignment_warnings"]), 3)
        self.assertTrue(all(w["issue"] == "not_multiple_of_128" for w in a["alignment_warnings"]))
        self.assertGreaterEqual(len(a["prefill_int8_crossings"]), 1)
        self.assertTrue(
            all(
                c["chosen_bits"] >= 6.0 and c["min_option_bits"] <= 5.0
                for c in a["prefill_int8_crossings"]
            )
        )

    def test_wide_layer_over_32_groups_uses_layer_frontier_fast(self):
        # 40 distinct tensors in a single layer -> triggers _layer_frontier_fast (len(groups) > 32).
        tensors = []
        for i in range(40):
            base_cost = 1.0 + 0.1 * i
            opts = [
                vc.TensorOption(bits=2.0, data_bytes=100, cost=base_cost * 2.35),
                vc.TensorOption(bits=2.5, data_bytes=125, cost=base_cost * 1.00),
                vc.TensorOption(bits=3.0, data_bytes=150, cost=base_cost * 0.48),
            ]
            tensors.append(
                vc.TensorSpec(
                    name=f"t{i}",
                    params=400,
                    role="mlp_down",
                    layer=0,
                    depth_u=0.0,
                    options=opts,
                )
            )
        layer = vc.LayerSpec(index=0, u=0.0, kappa=0.0, tensors=tensors)
        groups = vc._group_tensors(layer)
        self.assertEqual(len(groups), 40)
        fr, _grps = vc._layer_frontier(layer, bucket=25)
        self.assertGreater(len(fr), 5)
        self.assertEqual(fr[0][2][0], "__convex__")

        # Exact DP solution picks the highest-cost tensors for upgrades first.
        budget = 40 * 100 + 10 * 25  # room for exactly 10 single-step upgrades
        choices, used, _kld = vc._allocate_dp([layer], budget)
        self.assertLessEqual(used, budget)
        # Highest-cost indices (30..39) upgraded to >= 2.5 while lowest (0..19) stay at 2.0.
        self.assertGreater(
            sum(choices[f"t{i}"] for i in range(30, 40)),
            sum(choices[f"t{i}"] for i in range(0, 10)),
        )
        self.assertTrue(all(choices[f"t{i}"] == 2.0 for i in range(0, 20)))


if __name__ == "__main__":
    unittest.main()
