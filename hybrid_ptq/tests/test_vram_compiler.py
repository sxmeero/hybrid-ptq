"""CPU unit tests for the global VRAM DP compiler."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from hybrid_ptq.adapters import get_adapter, load_prior
from hybrid_ptq.adapters.qwen3_hybrid import build_qwen38_27b_spec
from hybrid_ptq.adapters.qwen4_moe import Qwen4MoeAdapter, build_qwen4_35b_spec
from hybrid_ptq.core import vram_compiler as vc

PRIOR_PATH = Path(__file__).resolve().parents[1] / "priors" / "qwen3_hybrid.json"
QWEN4_PRIOR_PATH = Path(__file__).resolve().parents[1] / "priors" / "qwen4_moe.json"


class TestVramCompiler(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = build_qwen38_27b_spec()
        cls.prior = load_prior(PRIOR_PATH)
        cls.adapter = get_adapter(name="qwen3_hybrid")

    def test_solves_27b_under_8_44gb_with_head6(self):
        res = vc.compile_allocation(
            self.spec,
            self.prior,
            resident_budget_gb=8.44,
            proxy_errors=None,
            adapter=self.adapter,
        )
        a = res["allocation"]
        choices = res["choices"]
        self.assertLessEqual(a["predicted_resident_gb"], 8.44)
        self.assertEqual(a["invariants"]["lm_head_bits"], 6.0)
        self.assertTrue(a["invariants"]["lm_head_in_global_dp"])
        self.assertTrue(a["invariants"]["lm_head_floor_ok"])
        self.assertEqual(a["invariants"]["embed_host_bits"], 16.0)
        self.assertEqual(a["invariants"]["mtp_floor_bits"], 5.0)
        self.assertLess(a["avg_bits_trunk"], 2.47)
        self.assertGreater(a["avg_bits_trunk"], 2.35)
        # all choices allowed; half-bit rates legal
        allowed = set(self.prior["allowed_bits"])
        for k, v in choices.items():
            self.assertIn(v, allowed, k)
        self.assertEqual(len(choices), 401)  # 400 trunk + lm_head inside DP
        self.assertEqual(choices["lm_head"], 6.0)
        # edge layers keep at least the prior edge floor (2.5 bpw); middle layers absorb 2.0-bit cuts
        edge = set(range(0, 5)) | set(range(59, 64))
        edge_floor = float(self.prior["floors"]["edge_min_bits"])
        for t in self.spec.trunk():
            if t.layer in edge:
                self.assertGreaterEqual(choices[t.name], edge_floor, t.name)
        depth = a["depth_profile"]
        mid_mean = (depth["layers_16_31"]["mean_bits"] + depth["layers_32_47"]["mean_bits"]) / 2.0
        self.assertLess(mid_mean, depth["layers_0_15"]["mean_bits"])
        # structure: middle layers absorb cuts; roles have valid bitrates and edge floor respected
        for role, mean_bits in a["role_mean_bits"].items():
            if role == "vocab_out":
                continue
            self.assertGreater(mean_bits, 1.99, role)
            self.assertLess(mean_bits, 4.0, role)
        # DP choices include lm_head at 6; ExLlamaV3 recipe covers only trunk tensors (head via -hb)
        self.assertEqual(choices["lm_head"], 6.0)
        self.assertEqual(a["head_bits_for_convert"], 6.0)
        # v6 review invariants: protected roles stay >=2.5 bpw, trunk uses only {2,2.5}
        role_floor = self.prior["floors"].get("role_min_bits", {})
        for t in self.spec.trunk():
            if t.role in role_floor:
                self.assertGreaterEqual(choices[t.name], role_floor[t.role], t.name)
            self.assertIn(choices[t.name], (2.0, 2.5), t.name)
        n_low = sum(1 for t in self.spec.trunk() if choices[t.name] == 2.0)
        self.assertLessEqual(n_low, 60, f"too many 2.0-bit trunk cells: {n_low}")
        yaml_txt = res["recipe_yaml"]
        self.assertIn("tensors:\n", yaml_txt)
        self.assertNotIn("lm_head", yaml_txt)
        n_lines = len([ln for ln in yaml_txt.splitlines() if ln.startswith("  ")])
        self.assertEqual(n_lines, 400)

    def test_params_weighted_allocation_beats_unweighted_total_error(self):
        # measured-like deterministic proxy errors from prior medians (includes layer variation)
        proxy = {}
        for t in self.spec.trunk():
            base = self.prior["proxy_error_prior"]["base_per_role"].get(t.role, 0.01)
            li = int(t.layer or 0)
            proxy[t.name] = {"k": 2.5, "err": base * (0.7 + 0.8 * ((li * 7) % 13) / 12.0)}
        res = vc.compile_allocation(
            self.spec,
            self.prior,
            resident_budget_gb=8.44,
            proxy_errors=proxy,
            adapter=self.adapter,
        )
        a = res["allocation"]
        self.assertEqual(a["proxy_source"], "measured")
        self.assertLessEqual(a["predicted_resident_gb"], 8.44)
        self.assertEqual(res["choices"]["lm_head"], 6.0)
        # params-weighted total proxy error must beat the unweighted-DP allocation at equal bytes
        p_unw = copy.deepcopy(self.prior)
        p_unw["params_weight_power"] = 0.0
        res_unw = vc.compile_allocation(
            self.spec,
            p_unw,
            resident_budget_gb=8.44,
            proxy_errors=proxy,
            adapter=self.adapter,
        )
        layers = vc.build_layers(self.spec, p_unw, proxy, adapter=self.adapter)
        cost_by_name = {}
        for layer in layers:
            for t in layer.tensors:
                cost_by_name[t.name] = {o.bits: o.cost for o in t.options}
        params = {t.name: t.params for t in self.spec.trunk()}

        def weighted_error(choices):
            tot = 0.0
            for name, c in cost_by_name.items():
                if name not in choices or name not in params:
                    continue
                k = min(c, key=lambda x: abs(x - choices[name]))
                tot += c[k] * (params[name] / 1e6)
            return tot

        self.assertLess(weighted_error(res["choices"]), weighted_error(res_unw["choices"]))
        # edge layers keep the prior floor; some middle-layer mlp_up_gate/ssm_in cells take 2.0 bpw
        edge_floor = float(self.prior["floors"]["edge_min_bits"])
        for t in self.spec.trunk():
            if t.layer in (0, 1, 2, 3, 4, 59, 60, 61, 62, 63):
                self.assertGreaterEqual(res["choices"][t.name], edge_floor, t.name)
        mid_cells = [
            res["choices"][t.name]
            for t in self.spec.trunk()
            if t.role in ("mlp_up_gate", "ssm_in") and t.layer is not None and 5 <= t.layer <= 58
        ]
        self.assertTrue(any(v == 2.0 for v in mid_cells))

    def test_byte_cap_enforced_and_infeasible_raises(self):
        res = vc.compile_allocation(
            self.spec, self.prior, resident_budget_gb=9.0, adapter=self.adapter
        )
        self.assertLessEqual(res["allocation"]["predicted_resident_gb"], 9.0)
        self.assertEqual(res["choices"]["lm_head"], 6.0)
        # minimum possible trunk (2.0) + head (6.0) is ~7.11 GB; 7.0 must be infeasible
        with self.assertRaises(ValueError):
            vc.compile_allocation(
                self.spec, self.prior, resident_budget_gb=7.0, adapter=self.adapter
            )

    def test_head_floor_invariants_reject_bad_priors(self):
        for field, bad in (("head_bits", 5.0), ("embed_bits", 8.0), ("mtp_bits", 4.0)):
            p = copy.deepcopy(self.prior)
            p["floors"][field] = bad
            with self.assertRaises(ValueError, msg=field):
                vc.compile_allocation(self.spec, p, resident_budget_gb=8.44, adapter=self.adapter)
        # head allowed set always respects >= 6 even if allowed_bits lists 5
        p = copy.deepcopy(self.prior)
        p["allowed_bits"] = [2.0, 2.5, 3.0, 5.0, 6.0, 8.0]
        res = vc.compile_allocation(self.spec, p, resident_budget_gb=8.44, adapter=self.adapter)
        self.assertGreaterEqual(res["choices"]["lm_head"], 6.0)

    def test_dp_budget_monotonicity(self):
        r1 = vc.compile_allocation(
            self.spec, self.prior, resident_budget_gb=8.44, adapter=self.adapter
        )
        r2 = vc.compile_allocation(
            self.spec, self.prior, resident_budget_gb=8.8, adapter=self.adapter
        )
        self.assertLessEqual(
            r2["allocation"]["predicted_kld_proxy"], r1["allocation"]["predicted_kld_proxy"] + 1e-9
        )

    def test_safetensors_autoshapes_compile(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = {
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "text_config": {
                    "model_type": "qwen3_5_text",
                    "num_hidden_layers": 2,
                    "hidden_size": 8,
                    "vocab_size": 16,
                },
            }
            Path(td, "config.json").write_text(json.dumps(cfg))
            tensors = {
                "model.language_model.embed_tokens.weight": torch.zeros(16, 8),
                "lm_head.weight": torch.zeros(16, 8),
                "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": torch.zeros(16, 8),
                "model.language_model.layers.0.linear_attn.in_proj_z.weight": torch.zeros(12, 8),
                "model.language_model.layers.0.linear_attn.out_proj.weight": torch.zeros(8, 6),
                "model.language_model.layers.0.mlp.up_proj.weight": torch.zeros(12, 8),
                "model.language_model.layers.0.mlp.gate_proj.weight": torch.zeros(12, 8),
                "model.language_model.layers.0.mlp.down_proj.weight": torch.zeros(8, 12),
                "model.language_model.layers.1.self_attn.q_proj.weight": torch.zeros(12, 8),
                "model.language_model.layers.1.self_attn.k_proj.weight": torch.zeros(2, 8),
                "model.language_model.layers.1.self_attn.v_proj.weight": torch.zeros(2, 8),
                "model.language_model.layers.1.self_attn.o_proj.weight": torch.zeros(8, 6),
                "model.language_model.layers.1.mlp.up_proj.weight": torch.zeros(12, 8),
                "model.language_model.layers.1.mlp.gate_proj.weight": torch.zeros(12, 8),
                "model.language_model.layers.1.mlp.down_proj.weight": torch.zeros(8, 12),
            }
            save_file(tensors, str(Path(td, "model.safetensors")))
            ad = get_adapter(td)
            spec = ad.load_model_spec(td)
            prior = copy.deepcopy(self.prior)
            prior["byte_model"] = {"overhead_per_tensor_bytes": 0, "head_overhead_bytes": 0}
            prior["edge_layers"] = 0
            trunk_params = sum(t.params for t in spec.trunk())
            head_params = spec.head().params
            budget_bytes = int(trunk_params * 2.7 / 8 + head_params * 6.0 / 8)
            res = vc.compile_allocation(
                spec, prior, resident_budget_gb=budget_bytes / 1e9, adapter=ad
            )
            self.assertEqual(res["choices"]["lm_head"], 6.0)
            self.assertEqual(len(res["choices"]), len(spec.trunk()) + 1)
            self.assertLessEqual(
                res["allocation"]["predicted_resident_gb"], budget_bytes / 1e9 + 1e-9
            )

    def test_recipe_yaml_formatting(self):
        y = vc.recipe_yaml({"b.t": 4.0, "a.t": 2.5, "lm_head": 6.0}, include_head=True)
        self.assertIn("tensors:\n", y)
        self.assertIn("  a.t: 2.5\n", y)
        self.assertIn("  b.t: 4\n", y)
        self.assertIn("  lm_head: 6\n", y)
        self.assertNotIn("2.50", y)

    def test_head_and_trunk_target_flexibility(self):
        # >2.5 bpw trunk and >6-bit lm_head targets are supported without changing the default solve.
        r_default = vc.compile_allocation(
            self.spec, self.prior, resident_budget_gb=8.44, adapter=self.adapter
        )
        self.assertEqual(r_default["choices"]["lm_head"], 6.0)
        self.assertLessEqual(r_default["allocation"]["avg_bits_trunk"], 2.5)
        r = vc.compile_allocation(
            self.spec,
            self.prior,
            resident_budget_gb=11.0,
            adapter=self.adapter,
            allowed_bits_trunk=self.prior["allowed_bits"],
            head_bits=8.0,
        )
        a = r["allocation"]
        self.assertEqual(r["choices"]["lm_head"], 8.0)
        self.assertGreater(a["avg_bits_trunk"], 2.5)
        self.assertLessEqual(a["predicted_resident_gb"], 11.0)
        self.assertEqual(a["floors"]["head_target_bits"], 8.0)
        self.assertTrue(a["invariants"]["lm_head_target_ok"])
        self.assertTrue(any(v >= 3.0 for k, v in r["choices"].items() if k != "lm_head"))
        self.assertEqual(r["recipe_yaml"].count("lm_head"), 0)
        with self.assertRaises(ValueError):
            vc.compile_allocation(
                self.spec, self.prior, resident_budget_gb=11.0, adapter=self.adapter, head_bits=5.0
            )
        with self.assertRaises(ValueError):
            vc.compile_allocation(
                self.spec, self.prior, resident_budget_gb=11.0, adapter=self.adapter, head_bits=7.0
            )

    def test_qwen4_analytic_overhead_ngram_excluded_and_12gb_cap(self):
        spec = build_qwen4_35b_spec()
        adapter = Qwen4MoeAdapter()
        prior = load_prior(QWEN4_PRIOR_PATH)
        r = vc.compile_allocation(spec, prior, resident_budget_gb=11.8, adapter=adapter)
        a = r["allocation"]
        self.assertLessEqual(a["predicted_resident_gb"], 11.8)
        self.assertEqual(a["overhead_mode"], "analytic_suh_svh")
        self.assertEqual(a["n_trunk_tensors"], 30982)
        self.assertEqual(len(r["choices"]), 30983)  # 30,982 trunk + lm_head inside DP
        self.assertEqual(r["choices"]["lm_head"], 6.0)
        self.assertGreaterEqual(a["nonquant_guard_bytes"], 700_000_000)
        expected_overhead = sum((t.shape[0] + t.shape[1]) * 2 + 4 for t in spec.trunk())
        expected_overhead += (spec.head().shape[0] + spec.head().shape[1]) * 2 + 4
        self.assertEqual(a["overhead_bytes"], expected_overhead)
        self.assertAlmostEqual(
            a["predicted_resident_gb"],
            (a["data_bytes"] + a["overhead_bytes"] + a["nonquant_guard_bytes"]) / 1e9,
            places=4,
        )
        self.assertNotIn("ngram", " ".join(r["choices"]))
        self.assertEqual(sum(1 for t in spec.trunk() if t.role == "moe_expert"), 30720)
        for t in spec.trunk():
            if t.role == "qsa_indexer":
                self.assertIn(r["choices"][t.name], (6.0, 8.0))
            if t.role == "moe_shared":
                self.assertIn(r["choices"][t.name], (4.0, 5.0, 6.0))
            if t.role == "ple_proj":
                self.assertIn(r["choices"][t.name], (4.0, 5.0, 6.0))
            if t.role == "moe_expert":
                self.assertGreaterEqual(r["choices"][t.name], 2.0)
                if t.layer is not None and (t.layer < 4 or t.layer >= 36):
                    self.assertGreaterEqual(r["choices"][t.name], 2.5)
        # analytic overhead must not include the 20.48B-param sidecar or the 165 KB flat overcount
        self.assertLess(a["overhead_bytes"], 0.25e9)
        self.assertGreater(a["predicted_trunk_gb"], 10.0)
        self.assertLess(a["predicted_trunk_gb"], 12.0)

    def test_parse_proxy_log(self):
        log = (
            "-- Quantized: model.language_model.layers.0.mlp.up_proj   bpw: 2.50  proxy_err: 0.007947  o.\n"
            "-- Quantized: model.language_model.layers.0   bpw: 2.50\n"
            "-- Quantized: lm_head   bpw: 6.00  proxy_err: 0.000051  o.\n"
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td, "c.log")
            p.write_text(log)
            d = vc.parse_proxy_log(p, adapter=self.adapter)
            self.assertEqual(len(d), 1)
            self.assertAlmostEqual(d["model.language_model.layers.0.mlp.up_proj"]["err"], 0.007947)

    def test_cli_resident_budget_auto_unlocks_higher_tiers(self):
        import json

        with tempfile.TemporaryDirectory() as td:
            r8 = Path(td, "r8.yaml")
            a8 = Path(td, "a8.json")
            rc8 = vc.main(
                [
                    "--geometry-27b",
                    "--resident-budget-gb",
                    "8.44",
                    "--out-recipe",
                    str(r8),
                    "--out-json",
                    str(a8),
                ]
            )
            self.assertEqual(rc8, 0)
            d8 = json.loads(a8.read_text(encoding="utf-8"))
            self.assertAlmostEqual(d8["predicted_resident_gb"], 8.4378, places=4)

            r12 = Path(td, "r12.yaml")
            a12 = Path(td, "a12.json")
            rc12 = vc.main(
                [
                    "--geometry-27b",
                    "--resident-budget-gb",
                    "12.0",
                    "--out-recipe",
                    str(r12),
                    "--out-json",
                    str(a12),
                ]
            )
            self.assertEqual(rc12, 0)
            d12 = json.loads(a12.read_text(encoding="utf-8"))
            self.assertGreater(d12["predicted_resident_gb"], 11.5)
            self.assertLessEqual(d12["predicted_resident_gb"], 12.0)
            self.assertGreater(d12["avg_bits_trunk"], 3.0)

    def test_cli_infeasible_budget_returns_rc2_clean_stderr(self):
        import contextlib
        import io

        from hybrid_ptq import cli

        with tempfile.TemporaryDirectory() as td:
            buf = io.StringIO()
            with contextlib.redirect_stderr(buf):
                rc = cli.main(
                    [
                        "compile",
                        "--geometry-27b",
                        "--resident-budget-gb",
                        "1.0",
                        "--out-recipe",
                        str(Path(td, "r.yaml")),
                        "--out-json",
                        str(Path(td, "a.json")),
                    ]
                )
            err = buf.getvalue()
            self.assertEqual(rc, 2)
            self.assertIn("error:", err)
            self.assertNotIn("Traceback", err)

    def test_cli_geometry_27b_rejects_mismatched_adapter(self):
        import contextlib
        import io

        from hybrid_ptq import cli

        with tempfile.TemporaryDirectory() as td:
            buf = io.StringIO()
            with contextlib.redirect_stderr(buf):
                rc = cli.main(
                    [
                        "compile",
                        "--geometry-27b",
                        "--adapter",
                        "foo",
                        "--out-recipe",
                        str(Path(td, "r.yaml")),
                        "--out-json",
                        str(Path(td, "a.json")),
                    ]
                )
            err = buf.getvalue()
            self.assertEqual(rc, 2)
            self.assertIn("error:", err)
            self.assertIn("foo", err)
            self.assertNotIn("Traceback", err)


if __name__ == "__main__":
    unittest.main()
