"""CPU regression & contract tests for v1.0.3 surgical hardening (B1-B3, B5-B8, B10, B13-B25)."""

from __future__ import annotations

import ast
import json
import os
import struct
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import save_file

from hybrid_ptq.adapters import get_adapter, load_prior
from hybrid_ptq.adapters.qwen3_hybrid import Qwen3HybridAdapter, build_qwen38_27b_spec
from hybrid_ptq.adapters.qwen4_moe import Qwen4MoeAdapter, build_qwen4_35b_spec
from hybrid_ptq.core import (
    atomic_io,
    convert_exl3,
    eval_suite,
    export_stock,
    fp32_state,
    kld_utils,
    onq_trainer,
    qwen4_onq,
    qwen4_pipeline,
    qwen4_reference,
    vram_compiler,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = REPO_ROOT / "hybrid_ptq"


class TestB2ContinuousTrunkUpgradeAndB5GateUpLock(unittest.TestCase):
    def test_27b_continuous_monotonic_feasibility_and_bit_exact_844(self):
        prior = load_prior(PKG_ROOT / "priors" / "qwen3_hybrid.json")
        caps = [8.44, 8.80, 9.20, 9.80, 10.10, 10.50, 12.0]
        preds = []
        with tempfile.TemporaryDirectory() as td:
            for cap in caps:
                r = Path(td) / f"r_{cap}.yaml"
                a = Path(td) / f"a_{cap}.json"
                rc = vram_compiler.main(
                    [
                        "--geometry-27b",
                        "--resident-budget-gb",
                        str(cap),
                        "--out-recipe",
                        str(r),
                        "--out-json",
                        str(a),
                    ]
                )
                self.assertEqual(rc, 0, f"cap={cap} failed")
                alloc = json.loads(a.read_text(encoding="utf-8"))
                pred = alloc["predicted_resident_gb"]
                self.assertLessEqual(pred, cap + 1e-4)
                preds.append(pred)
        # 8.44 GB stays bit-identical at 8.4378 GB
        self.assertAlmostEqual(preds[0], 8.4378, places=4)
        # Monotonically non-decreasing across the previously infeasible (8.622, 10.148) band
        for a, b in zip(preds, preds[1:], strict=False):
            self.assertLessEqual(a, b + 1e-4)
        self.assertGreater(preds[2], 8.9)  # 9.20 GB actually uses the budget
        self.assertGreater(preds[4], 9.8)  # 10.10 GB actually uses the budget
        # Continuous upgrade union present in both priors
        self.assertIn(2.0, prior["allowed_bits_trunk_upgrade"])
        self.assertIn(2.5, prior["allowed_bits_trunk_upgrade"])
        q4_prior = load_prior(PKG_ROOT / "priors" / "qwen4_moe.json")
        self.assertIn(2.0, q4_prior["allowed_bits_trunk_upgrade"])
        self.assertIn(2.5, q4_prior["allowed_bits_trunk_upgrade"])

    def test_qwen4_moe_expert_gate_equals_up_no_502_violations(self):
        spec = build_qwen4_35b_spec()
        adapter = Qwen4MoeAdapter()
        prior = load_prior(PKG_ROOT / "priors" / "qwen4_moe.json")
        # Both prior-only and distinct-proxy-error solves must satisfy gate_proj == up_proj
        res_prior = vram_compiler.compile_allocation(
            spec, prior, resident_budget_gb=11.80, adapter=adapter
        )
        ch = res_prior["choices"]
        mismatches = [
            k
            for k, v in ch.items()
            if ".mlp.experts." in k
            and k.endswith(".gate_proj")
            and ch.get(k[: -len(".gate_proj")] + ".up_proj") != v
        ]
        self.assertEqual(mismatches, [])

        # Adversarial distinct errors where gate and up have opposite errors on every expert
        proxy = {}
        for i, t in enumerate(spec.trunk()):
            err = 0.005 if t.name.endswith(".gate_proj") else 0.030 + 1e-6 * (i % 256)
            proxy[t.name] = {"k": 2.5, "err": err}
        res_adv = vram_compiler.compile_allocation(
            spec, prior, resident_budget_gb=11.80, proxy_errors=proxy, adapter=adapter
        )
        ch2 = res_adv["choices"]
        mismatches2 = [
            k
            for k, v in ch2.items()
            if ".mlp.experts." in k
            and k.endswith(".gate_proj")
            and ch2.get(k[: -len(".gate_proj")] + ".up_proj") != v
        ]
        self.assertEqual(mismatches2, [])

    def test_allow_below_floor_opt_in_default_false(self):
        spec = build_qwen38_27b_spec()
        adapter = get_adapter(name="qwen3_hybrid")
        prior = load_prior(PKG_ROOT / "priors" / "qwen3_hybrid.json")
        with self.assertRaises(ValueError):
            vram_compiler.compile_allocation(
                spec, prior, resident_budget_gb=8.44, adapter=adapter, head_bits=5.0
            )
        res = vram_compiler.compile_allocation(
            spec,
            prior,
            resident_budget_gb=8.44,
            adapter=adapter,
            head_bits=5.0,
            allow_below_floor=True,
        )
        self.assertEqual(res["choices"]["lm_head"], 5.0)
        convert_exl3.validate_invariants(5.0, 16.0, 5.0, "mul1", allow_below_floor=True)
        qwen4_pipeline.validate_qwen4_convert_args(
            2.5, 5.0, 5.0, 16.0, 6.0, 4, "mul1", allow_below_floor=True
        )


class TestB3NgramBitsAndPrefix(unittest.TestCase):
    def _write_fake_ngram(self, path: Path, prefix: str, k_bits: int) -> None:
        payload = b"\x00" * 2048
        hdr = {
            "__metadata__": {"format": "exl3_ngram_trellis", "K": str(k_bits)},
            f"{prefix}.shard_0.trellis": {
                "dtype": "U8",
                "shape": [2048],
                "data_offsets": [0, 2048],
            },
        }
        hb = json.dumps(hdr).encode("utf-8")
        path.write_bytes(struct.pack("<Q", len(hb)) + hb + payload)

    def test_ngram_file_ok_parameterized_bits_and_config_prefix(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            (tdp / "config.json").write_text(
                json.dumps({"text_config": {"ple_layer_ids": [4]}}), encoding="utf-8"
            )
            prefix = qwen4_pipeline._expected_ngram_prefix_from_config(tdp)
            self.assertEqual(
                prefix, "model.language_model.layers.3.ple.ple_embedding.ngram_embedding"
            )
            p4 = tdp / "ng4.safetensors"
            self._write_fake_ngram(p4, prefix, 4)
            self.assertTrue(qwen4_pipeline._ngram_file_ok(p4, prefix, expected_bits=4))
            self.assertFalse(qwen4_pipeline._ngram_file_ok(p4, prefix, expected_bits=8))
            # 2-arg backwards compatibility defaults to expected_bits=8
            self.assertFalse(qwen4_pipeline._ngram_file_ok(p4, prefix))
            p8 = tdp / "ng8.safetensors"
            self._write_fake_ngram(p8, prefix, 8)
            self.assertTrue(qwen4_pipeline._ngram_file_ok(p8, prefix))


class TestB25SemverAndOptionalMtp(unittest.TestCase):
    def test_parse_semver_and_v180_passes_check_api(self):
        self.assertEqual(convert_exl3.parse_semver("1.7.6"), (1, 7, 6))
        self.assertEqual(convert_exl3.parse_semver("v1.8.0"), (1, 8, 0))
        self.assertEqual(convert_exl3.parse_semver("v1.8.0-3-g44dbd46"), (1, 8, 0))
        self.assertGreater(convert_exl3.parse_semver("1.8.0"), convert_exl3.parse_semver("1.7.6"))
        self.assertLess(convert_exl3.parse_semver("1.7.5"), convert_exl3.parse_semver("1.7.6"))

        # Mock exllamav3 modules so check_exllamav3_api runs purely on CPU
        fake_cm = types.SimpleNamespace(
            parser=types.SimpleNamespace(format_help=lambda: "--recipe -eb -hb -mb -cb"),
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
            mock.patch.dict(sys.modules, mods),
            mock.patch.object(convert_exl3, "get_exllamav3_version", return_value="1.8.0"),
        ):
            info = convert_exl3.check_exllamav3_api()
            self.assertFalse(info.get("version_mismatch", False))
            self.assertEqual(info["recommended"], "1.8.0")
        with (
            mock.patch.dict(sys.modules, mods),
            mock.patch.object(convert_exl3, "get_exllamav3_version", return_value="1.6.3"),
        ):
            info_old = convert_exl3.check_exllamav3_api()
            self.assertTrue(info_old.get("version_mismatch"))

    def test_optional_mtp_bits_omits_mb_flag(self):
        convert_exl3.validate_invariants(6.0, 16.0, None, "mul1")
        argv = convert_exl3.build_convert_argv(
            "/hf", "/work", "/out", 2.0, None, head_bits=6.0, mtp_bits=None
        )
        self.assertNotIn("-mb", argv)
        argv_with = convert_exl3.build_convert_argv(
            "/hf", "/work", "/out", 2.0, None, head_bits=6.0, mtp_bits=5.0
        )
        self.assertIn("-mb", argv_with)


class TestB6PaddedVocabMaskAndB7B8Trainers(unittest.TestCase):
    def test_mask_padded_vocab_and_v_rem_and_svh_grad_freeze(self):
        torch.manual_seed(0)
        # Vocab size 12 with 4 trailing padded columns (valid_vocab=8) having huge logits
        logits = torch.zeros((2, 12), dtype=torch.float32)
        logits[:, 0] = 2.0
        logits[:, 8:] = 50.0  # padded tail would dominate unmasked softmax/argmax
        masked = kld_utils.mask_padded_vocab(logits, valid_vocab=8)
        self.assertTrue(torch.isneginf(masked[:, 8:]).all().item())
        self.assertTrue((masked.argmax(dim=-1) == 0).all().item())

        # dynamic_kl_from_logits uses valid_vocab for softmax and v_rem
        t_idx = torch.tensor([[0, 1], [0, 1]], dtype=torch.long)
        t_logp = torch.log(torch.tensor([[0.8, 0.1], [0.8, 0.1]], dtype=torch.float32))
        t_tail = torch.tensor([0.1, 0.1], dtype=torch.float32)
        rl, kl, _m = onq_trainer.dynamic_kl_from_logits(
            logits, t_idx, t_logp, t_tail, student_topk=2, valid_vocab=8
        )
        self.assertTrue(torch.isfinite(rl).all().item())
        self.assertLess(float(kl.mean().item()), 1.0)  # unmasked would be ~48.0

        # _ChunkedLMHeadKL freezes lm_head.svh[valid_vocab:] gradients
        w = torch.randn(4, 12, dtype=torch.float32)
        layer = onq_trainer.DenseUnitLayer(w)
        hidden = torch.randn(2, 4, dtype=torch.float32, requires_grad=True)
        svh = torch.ones(12, dtype=torch.float32, requires_grad=True)
        loss = onq_trainer.chunked_lm_head_dynamic_kl(
            hidden,
            layer,
            svh,
            t_idx,
            t_logp,
            t_tail,
            chunk_size=2,
            student_topk=2,
            valid_vocab=8,
        )
        loss.backward()
        self.assertIsNotNone(svh.grad)
        self.assertTrue(torch.all(svh.grad[8:] == 0.0).item())
        self.assertGreater(float(svh.grad[:8].abs().sum().item()), 0.0)

    def test_gated_rmsnorm_fp32_multiply_avoids_fp16_ulp_stall(self):
        # Step delta of 2.5e-5 is << FP16 ULP (~9.77e-4 near 1.0)
        x = torch.ones((1, 1, 4), dtype=torch.float16)
        gate = torch.ones((1, 1, 4), dtype=torch.float16)
        w1 = torch.ones(4, dtype=torch.float32)
        w2 = w1 + 2.5e-5
        for cls in (onq_trainer.TrainableRMSNormGated, qwen4_onq.TrainableRMSNormGatedQ4):
            m = cls(1e-6, w1)
            out = m(x, gate)
            out.float().sum().backward()
            self.assertIsNotNone(m.weight.grad)
            self.assertTrue(torch.isfinite(m.weight.grad).all().item())
            # Ensure weight stays FP32 during multiply (no premature .to(fp16) zeroing tiny grads)
            self.assertGreater(float(m.weight.grad.abs().sum().item()), 0.0)
            m2 = cls(1e-6, w2)
            # In FP32, w2 != w1 even though w2.half() == w1.half()
            self.assertTrue(torch.equal(w1.half(), w2.half()))
            self.assertFalse(torch.equal(m.weight.data, m2.weight.data))

    def test_materialize_nonquant_preserves_bf16_host_embed_and_backbone_embeddings(self):
        for fn in (onq_trainer.materialize_nonquant, qwen4_onq.materialize_nonquant):
            with torch.device("meta"):
                m = nn.Module()
                m.embed_tokens = nn.Embedding(8, 4)
                m.backbone = nn.Module()
                m.backbone.embeddings = nn.Embedding(8, 4)
                m.A_log = nn.Parameter(torch.empty(4))
                m.guard = nn.Parameter(torch.empty(4))
            tensors = {
                "embed_tokens.weight": torch.randn(8, 4, dtype=torch.bfloat16),
                "backbone.embeddings.weight": torch.randn(8, 4, dtype=torch.bfloat16),
                "A_log": torch.randn(4, dtype=torch.float16),
                "guard": torch.randn(4, dtype=torch.bfloat16),
            }
            fn(m, tensors, device="cpu", embed_device="cpu")
            self.assertEqual(m.embed_tokens.weight.dtype, torch.bfloat16)
            self.assertEqual(m.backbone.embeddings.weight.dtype, torch.bfloat16)
            self.assertEqual(m.A_log.dtype, torch.float32)
            self.assertEqual(m.guard.dtype, torch.float16)


class TestB13B14B15B16B20B21B22B23B24(unittest.TestCase):
    def test_b13_unified_sidecar_and_nemotron_keys(self):
        q4 = Qwen4MoeAdapter()
        sidecar_keys = [
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.trellis",
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.head_bias",
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.head_offsets",
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.head_vocab_sizes",
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.layer_multipliers",
            "model.language_model.layers.1.ple.ple_embedding.signs",
        ]
        for k in sidecar_keys:
            self.assertTrue(export_stock.is_ple_sidecar_key(k), k)
            self.assertEqual(export_stock.group_of(k), "ngram_sidecar", k)
            self.assertTrue(q4.is_sidecar_key(k), k)
            self.assertTrue(export_stock.is_stock_tensor_key(k), k)

        # Stock Nemotron Omni suffixes & namespaces
        for k in (
            "language_model.backbone.layers.0.mixer.D",
            "language_model.backbone.layers.1.mixer.gate.e_score_correction_bias",
            "vision_model.summary_idxs",
        ):
            self.assertTrue(export_stock.is_stock_tensor_key(k), k)
        self.assertEqual(export_stock.group_of("vision_model.patch.weight"), "vision")
        self.assertEqual(export_stock.group_of("mlp1.0.weight"), "vision")
        self.assertEqual(export_stock.group_of("vision_projector.0.weight"), "vision")
        self.assertEqual(export_stock.group_of("language_model.lm_head.trellis"), "lm_head")
        self.assertEqual(export_stock.group_of("language_model.mtp.0.weight"), "mtp")
        self.assertEqual(
            export_stock.group_of("language_model.backbone.embeddings.weight"), "embed"
        )

    def test_sharded_ngram_sidecar_param_accounting(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # 2 shards x 100 rows x row_dim 16 = 3200 params + 20 aux = 3220 (NOT 2 * 200 * 16!)
            save_file(
                {
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.trellis": torch.zeros(
                        (100, 9), dtype=torch.int16
                    ),
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.trellis": torch.zeros(
                        (100, 9), dtype=torch.int16
                    ),
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.head_bias": torch.zeros(
                        (20,), dtype=torch.float16
                    ),
                },
                str(tdp / "ngram_embedding.safetensors"),
                metadata={
                    "format": "exl3_ngram_trellis",
                    "rows": "200",
                    "shard_rows": "100",
                    "row_dim": "16",
                },
            )
            acct = export_stock.analyze_exl3(tdp)
            self.assertEqual(acct["params_by_group"]["ngram_sidecar"], 3220)

    def test_b15_nested_text_config_and_llm_config_fp32_patch(self):
        class DummyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = types.SimpleNamespace(
                    text_config=types.SimpleNamespace(mamba_ssm_dtype="bfloat16"),
                    llm_config=types.SimpleNamespace(mamba_ssm_cache_dtype="bfloat16"),
                )

        m = DummyModel()
        info = fp32_state.patch_hf_gdn_fp32(m)
        self.assertTrue(info["config_patched"])
        self.assertEqual(m.config.text_config.mamba_ssm_dtype, "float32")
        self.assertEqual(m.config.llm_config.mamba_ssm_cache_dtype, "float32")
        self.assertIn("config.text_config.mamba_ssm_dtype", info["patched_configs"])
        self.assertIn("config.llm_config.mamba_ssm_cache_dtype", info["patched_configs"])

    def test_b20_qwen3_hybrid_role_of_weight_strip_and_exact_26238464_guards(self):
        adapter = Qwen3HybridAdapter()
        self.assertEqual(
            adapter.role_of("model.language_model.layers.0.linear_attn.in_proj_a.weight"),
            "fp16_guard",
        )
        self.assertEqual(
            adapter.role_of("model.language_model.layers.0.linear_attn.in_proj_b.weight"),
            "fp16_guard",
        )
        self.assertEqual(
            adapter.role_of("model.language_model.layers.0.linear_attn.conv1d.weight"),
            "fp16_guard",
        )
        spec = build_qwen38_27b_spec()
        self.assertEqual(len(spec.trunk()), 400)
        guards = [
            t
            for t in spec.tensors
            if not (t.is_embed or t.is_head or t.is_mtp or t.is_vision or t.is_sidecar)
            and not t.is_quantizable_linear
        ]
        guard_params = sum(t.params for t in guards)
        guard_bytes = sum(t.guard_storage_bytes() for t in guards)
        self.assertEqual(guard_params, 26_238_464)
        self.assertEqual(guard_bytes, 52_486_144)
        self.assertTrue(all(t.fp16_guard or t.fp32_guard for t in guards))

    def test_b21_chunked_lm_head_kl_releases_cache_on_error(self):
        w = torch.randn(4, 8, dtype=torch.float32)
        layer = onq_trainer.DenseUnitLayer(w)
        hidden = torch.randn(2, 4, dtype=torch.float32, requires_grad=True)
        svh = torch.ones(8, dtype=torch.float32, requires_grad=True)
        t_idx = torch.zeros((2, 2), dtype=torch.long)
        t_logp = torch.zeros((2, 2), dtype=torch.float32)
        empty_mask = torch.zeros(2, dtype=torch.bool)
        with self.assertRaises(ValueError):
            onq_trainer.chunked_lm_head_dynamic_kl(
                hidden, layer, svh, t_idx, t_logp, gen_mask=empty_mask
            )
        self.assertIsNone(layer._cached_weight)

    def test_b22_kld_utils_asserts_fp32_and_restores_ngram_env(self):
        class _LayerKey:
            layer_idx = 0

        class FakeCache:
            def __init__(self, dtype):
                self.recurrent_layers = {
                    _LayerKey(): types.SimpleNamespace(recurrent_state=torch.zeros(2, dtype=dtype))
                }

        fake_exl3 = types.ModuleType("exllamav3")
        fake_exl3.Config = types.SimpleNamespace(from_directory=lambda _d: object())
        fake_exl3.Model = types.SimpleNamespace(
            from_config=lambda _c: types.SimpleNamespace(load=lambda _dev: None)
        )
        fake_exl3.Cache = lambda _m, **kw: FakeCache(torch.float16)
        fake_cache_mod = types.ModuleType("exllamav3.cache")
        fake_cache_mod.CacheLayer_quant = object()
        old_env = os.environ.get("EXL3_NGRAM_STREAM")
        os.environ["EXL3_NGRAM_STREAM"] = "1"
        try:
            with mock.patch.dict(
                sys.modules, {"exllamav3": fake_exl3, "exllamav3.cache": fake_cache_mod}
            ):
                with self.assertRaises(AssertionError):
                    kld_utils.load_model_with_cache("/fake", 256, kv_bits=0, ngram_ram=True)
            self.assertEqual(os.environ.get("EXL3_NGRAM_STREAM"), "1")
        finally:
            if old_env is None:
                os.environ.pop("EXL3_NGRAM_STREAM", None)
            else:
                os.environ["EXL3_NGRAM_STREAM"] = old_env

    def test_b16_empty_all_ids_raises_clear_value_error(self):
        fake_ref = types.SimpleNamespace(n_docs=1, docs=[{"tokens": 10000}])
        fake_mod = types.SimpleNamespace(Reference=lambda _d: fake_ref)
        with (
            mock.patch.object(kld_utils, "load_score_module", return_value=fake_mod),
            self.assertRaises(ValueError) as ctx,
        ):
            eval_suite.eval_public_kld("/m", "/g", "/s.py", max_tokens=512)
        self.assertIn("0 docs remain", str(ctx.exception))

    def test_b23_export_stock_cap_violation_raises_value_error_not_system_exit(self):
        with tempfile.TemporaryDirectory() as td:
            save_file(
                {
                    "model.language_model.layers.0.mlp.up_proj.trellis": torch.zeros(
                        (256, 256), dtype=torch.int16
                    ),
                    "model.language_model.layers.0.mlp.up_proj.suh": torch.ones(
                        256, dtype=torch.float16
                    ),
                    "model.language_model.layers.0.mlp.up_proj.svh": torch.ones(
                        256, dtype=torch.float16
                    ),
                },
                str(Path(td) / "model.safetensors"),
            )
            with self.assertRaises(ValueError):
                export_stock.main(["--model-dir", td, "--resident-cap-gb", "0.00005"])

    def test_b24_balanced_sampler_guards_empty_and_zero_weights(self):
        with self.assertRaises(ValueError):
            onq_trainer.BalancedSampler([])
        seg = [{"domain": "prose", "input_ids": torch.tensor([1, 2])}]
        with self.assertRaises(ValueError):
            onq_trainer.BalancedSampler(seg, weights={"prose": 0.0})
        with self.assertRaises(ValueError):
            onq_trainer.BalancedSampler(seg, weights={"prose": -1.0})

    def test_b1_b17_cli_flags_on_both_trainers_and_qwen4_reference_restore(self):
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
                    "--device",
                    "cuda:1",
                    "--trust-remote-code",
                    "--raw-padded-vocab",
                    "--no-export",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertEqual(captured["a27"].device, "cuda:1")
            self.assertTrue(captured["a27"].trust_remote_code)
            self.assertTrue(captured["a27"].raw_padded_vocab)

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
                    "--device",
                    "cuda:1",
                    "--trust-remote-code",
                    "--valid-vocab",
                    "248077",
                    "--no-export",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertEqual(captured["aq4"].device, "cuda:1")
            self.assertTrue(captured["aq4"].trust_remote_code)
            self.assertEqual(captured["aq4"].valid_vocab, 248077)

        # Verify qwen4_reference.write_kld_golden writes all artifacts atomically & masks padded vocab
        with tempfile.TemporaryDirectory() as td:
            docs = [
                {
                    "source": "s",
                    "tokens": torch.tensor([1, 2, 3, 4], dtype=torch.long),
                    "score_from": 1,
                }
            ]
            hidden_rows = [torch.zeros((4, 4), dtype=torch.float32)]

            class FakeHead:
                out_features = 10

                def forward(self, h, _p):
                    out = torch.zeros((1, h.shape[1], 10), dtype=torch.float32)
                    out[..., 2] = 5.0
                    out[..., 8:] = 99.0  # padded tail
                    return out

            with mock.patch.object(
                qwen4_reference,
                "score_hidden_to_logits",
                side_effect=lambda head, hidden, device=0, chunk_rows=32: [
                    (0, head.forward(hidden.unsqueeze(0), {})[0])
                ],
            ):
                meta = qwen4_reference.write_kld_golden(
                    td, docs, hidden_rows, FakeHead(), top=4, valid_vocab=8
                )
            self.assertEqual(meta["valid_vocab"], 8)
            for fname in ("tokens.i32", "top.bin", "rows.f32", "gen.u8", "kld.json"):
                self.assertTrue((Path(td) / fname).is_file(), fname)

    def test_b14_b18_ast_guards_no_prod_asserts_and_atomic_writes_only(self):
        prod_asserts = []
        raw_writes = []
        for p in sorted(PKG_ROOT.rglob("*.py")):
            if "tests" in p.parts:
                continue
            rel = str(p.relative_to(PKG_ROOT)).replace("\\", "/")
            tree = ast.parse(p.read_text(encoding="utf-8"), str(p))
            for node in ast.walk(tree):
                if isinstance(node, ast.Assert):
                    prod_asserts.append((rel, node.lineno))
                if isinstance(node, ast.Call) and rel != "core/atomic_io.py":
                    fn = node.func
                    name = (
                        fn.attr
                        if isinstance(fn, ast.Attribute)
                        else (fn.id if isinstance(fn, ast.Name) else "")
                    )
                    if name in ("write_text", "write_bytes", "save_file"):
                        raw_writes.append((rel, node.lineno, name))
                    elif name == "save" and isinstance(fn, ast.Attribute):
                        if isinstance(fn.value, ast.Name) and fn.value.id == "torch":
                            raw_writes.append((rel, node.lineno, "torch.save"))
        self.assertEqual(prod_asserts, [], f"production assert statements found: {prod_asserts}")
        self.assertEqual(raw_writes, [], f"non-atomic writes found outside atomic_io: {raw_writes}")

    def test_b14_safe_rmtree_clears_readonly_files(self):
        with tempfile.TemporaryDirectory() as td:
            sub = Path(td) / "ro_dir"
            sub.mkdir()
            f = sub / "f.txt"
            atomic_io.atomic_write_text(f, "hello")
            os.chmod(f, 0o444)
            atomic_io.safe_rmtree(sub)
            self.assertFalse(sub.exists())

    def test_b6_kld_utils_rejects_unmasked_golden_with_smaller_valid_vocab(self):
        class FakeHead:
            def forward(self, h, _p):
                return torch.zeros((h.shape[0], 10), dtype=torch.float32)

        head_dt = np.dtype([("id", "<i4"), ("lp", "<f4")])
        head_arr = np.zeros((1, 2), dtype=head_dt)
        head_arr[0, 0] = (9, -0.2)  # teacher id in padded tail >= valid_vocab=8
        head_arr[0, 1] = (1, -2.0)
        rows_arr = np.array([[0.5, 0.0, 0.05]], dtype=np.float32)
        ref = types.SimpleNamespace(
            docs=[{"tokens": 3, "score_from": 1, "row0": 0}],
            head=head_arr,
            rows=rows_arr,
            doc_tokens=lambda _i: np.array([1, 2, 3], dtype=np.int32),
        )
        h = torch.zeros((3, 4), dtype=torch.float32)
        with self.assertRaises(ValueError) as ctx:
            kld_utils._score_hidden_rows(
                FakeHead(),
                h,
                np.array([1]),
                ref,
                0,
                np.array([0]),
                device="cpu",
                valid_vocab=8,
            )
        self.assertIn("valid_vocab=8", str(ctx.exception))

        kls, _t1, _nq, _np = kld_utils._score_hidden_rows(
            FakeHead(),
            h,
            np.array([1]),
            ref,
            0,
            np.array([0]),
            device="cpu",
            valid_vocab=None,
        )
        self.assertTrue(torch.isfinite(kls[0]).all().item())

    def test_b6_eval_suite_golden_valid_vocab_auto_align(self):
        with tempfile.TemporaryDirectory() as td:
            p_legacy = Path(td) / "legacy"
            p_legacy.mkdir()
            atomic_io.atomic_write_text(
                p_legacy / "kld.json", json.dumps({"n_vocab": 248320, "rows": 10})
            )
            p_masked = Path(td) / "masked"
            p_masked.mkdir()
            atomic_io.atomic_write_text(
                p_masked / "kld.json",
                json.dumps({"n_vocab": 248320, "valid_vocab": 248077, "rows": 10}),
            )
            self.assertIsNone(eval_suite._golden_valid_vocab(p_legacy, None, False))
            self.assertEqual(eval_suite._golden_valid_vocab(p_masked, None, False), 248077)
            self.assertEqual(eval_suite._golden_valid_vocab(p_legacy, 248064, False), 248064)
            self.assertIsNone(eval_suite._golden_valid_vocab(p_masked, 248064, True))


if __name__ == "__main__":
    unittest.main()
