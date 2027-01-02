"""CPU unit tests for v1.0.2 security, numerical, algorithmic, packaging, and I/O hardening."""

from __future__ import annotations

import json
import re
import struct
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file

import hybrid_ptq
from hybrid_ptq.adapters import get_adapter, load_prior
from hybrid_ptq.adapters.qwen3_hybrid import Qwen3HybridAdapter, build_qwen38_27b_spec
from hybrid_ptq.adapters.qwen4_moe import Qwen4MoeAdapter, build_qwen4_35b_spec
from hybrid_ptq.adapters.safetensors_shapes import read_safetensors_shapes
from hybrid_ptq.core import (
    accept_gate,
    atomic_io,
    calibrate,
    convert_exl3,
    eval_suite,
    export_stock,
    fp32_state,
    kld_utils,
    onq_trainer,
    qwen4_onq,
    qwen4_pipeline,
    qwen4_targets,
    vram_compiler,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestVersionSync(unittest.TestCase):
    def test_version_matches_pyproject_citation_and_readme(self):
        py_txt = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        m_py = re.search(r'^version\s*=\s*"([^"]+)"', py_txt, re.M)
        self.assertIsNotNone(m_py)
        py_ver = m_py.group(1)

        cff_txt = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
        m_cff = re.search(r'^version:\s*"([^"]+)"', cff_txt, re.M)
        self.assertIsNotNone(m_cff)
        cff_ver = m_cff.group(1)

        rd_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        m_rd = re.search(r"version\s*=\s*\{([^}]+)\}", rd_txt)
        self.assertIsNotNone(m_rd)
        rd_ver = m_rd.group(1)

        self.assertEqual(hybrid_ptq.__version__, py_ver)
        self.assertEqual(cff_ver, py_ver)
        self.assertEqual(rd_ver, py_ver)


class TestTrustRemoteCodeOptIn(unittest.TestCase):
    def test_load_hf_tokenizer_defaults_false_and_gives_actionable_error(self):
        seen = {}

        class FakeAutoTok:
            @staticmethod
            def from_pretrained(path, trust_remote_code=False):
                seen["trust_remote_code"] = trust_remote_code
                if not trust_remote_code:
                    raise ValueError("custom code required")
                return "OK_TOK"

        fake_tf = types.ModuleType("transformers")
        fake_tf.AutoTokenizer = FakeAutoTok
        old = sys.modules.get("transformers")
        sys.modules["transformers"] = fake_tf
        try:
            with self.assertRaises(ValueError) as ctx:
                eval_suite.load_hf_tokenizer("/fake/qwen4")
            self.assertFalse(seen["trust_remote_code"])
            self.assertIn("--trust-remote-code", str(ctx.exception))

            tok = eval_suite.load_hf_tokenizer("/fake/qwen4", trust_remote_code=True)
            self.assertEqual(tok, "OK_TOK")
            self.assertTrue(seen["trust_remote_code"])
        finally:
            if old is None:
                sys.modules.pop("transformers", None)
            else:
                sys.modules["transformers"] = old


class TestFP32StateHardening(unittest.TestCase):
    def test_list_tuple_only_inspected_and_cast_under_state_key(self):
        non_state_t = torch.zeros(2, dtype=torch.float16)
        state_t = torch.zeros(2, dtype=torch.bfloat16)
        tuple_state_t = torch.zeros(2, dtype=torch.float16)
        payload = {
            "logits": [non_state_t],
            "other_tuple": (torch.zeros(2, dtype=torch.float16),),
            "ssm_state": [state_t],
            "conv_states": (tuple_state_t,),
        }
        dtypes = fp32_state.inspect_recurrent_dtypes(payload)
        self.assertIn("ssm_state[0]", dtypes)
        self.assertIn("conv_states[0]", dtypes)
        self.assertNotIn("logits[0]", dtypes)
        self.assertNotIn("other_tuple[0]", dtypes)

        cast_n = fp32_state.cast_recurrent_to_fp32(payload)
        self.assertEqual(cast_n, 1)
        self.assertEqual(payload["logits"][0].dtype, torch.float16)
        self.assertEqual(payload["ssm_state"][0].dtype, torch.float32)

    def test_private_state_attrs_allowed_dunder_excluded_and_require_nonempty(self):
        self.assertTrue(fp32_state.is_state_name("_recurrent_state"))
        self.assertTrue(fp32_state.is_state_name("_ssm_state"))
        self.assertTrue(fp32_state.is_state_name("_conv_state"))
        self.assertFalse(fp32_state.is_state_name("__recurrent_state__"))
        self.assertFalse(fp32_state.is_state_name("__dict__"))

        with self.assertRaises(AssertionError):
            fp32_state.assert_recurrent_fp32({}, "empty")
        self.assertEqual(fp32_state.assert_recurrent_fp32({}, "empty", require_nonempty=False), {})

    def test_inspect_exllamav3_cache_checks_conv_and_ssm_state(self):
        class FakeInst:
            layer_idx = 3

        class FakeLayerState:
            def __init__(self, rec_dtype=torch.float32, ssm_dtype=torch.float32):
                self.recurrent_state = torch.zeros(2, dtype=rec_dtype)
                # Stock ExLlamaV3 allocates conv_state in BF16/FP16 even with recurrent_dtype=float.
                self.conv_state = torch.zeros(2, dtype=torch.bfloat16)
                self.ssm_state = torch.zeros(2, dtype=ssm_dtype)

        cache_ok = types.SimpleNamespace(recurrent_layers={FakeInst(): FakeLayerState()})
        dtypes_diag = fp32_state.inspect_exllamav3_cache(cache_ok, include_conv=True)
        self.assertEqual(dtypes_diag["FakeInst[3]"], "torch.float32")
        self.assertEqual(dtypes_diag["FakeInst[3].conv_state"], "torch.bfloat16")
        self.assertEqual(dtypes_diag["FakeInst[3].ssm_state"], "torch.float32")
        # Stock BF16 conv_state must NOT falsely trip assert_exllamav3_cache_fp32.
        checked = fp32_state.assert_exllamav3_cache_fp32(cache_ok, "stock_conv_bf16")
        self.assertEqual(set(checked.keys()), {"FakeInst[3]", "FakeInst[3].ssm_state"})

        # Non-FP32 recurrent_state or ssm_state MUST still raise AssertionError.
        cache_bad_rec = types.SimpleNamespace(
            recurrent_layers={FakeInst(): FakeLayerState(rec_dtype=torch.float16)}
        )
        with self.assertRaises(AssertionError):
            fp32_state.assert_exllamav3_cache_fp32(cache_bad_rec, "rec_fp16")
        cache_bad_ssm = types.SimpleNamespace(
            recurrent_layers={FakeInst(): FakeLayerState(ssm_dtype=torch.bfloat16)}
        )
        with self.assertRaises(AssertionError):
            fp32_state.assert_exllamav3_cache_fp32(cache_bad_ssm, "ssm_bf16")

    def test_patch_hf_gdn_fp32_hooks_by_module_name(self):
        class LinearAttnBlock(nn.Module):
            def forward(self, x):
                return x

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear_attn = LinearAttnBlock()

        info = fp32_state.patch_hf_gdn_fp32(Model())
        self.assertGreaterEqual(info["hooked"], 1)


class TestNaNProofFloorsAndGeometryFallback(unittest.TestCase):
    def test_nan_inf_rejected_in_convert_and_compiler_invariants(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                convert_exl3.validate_invariants(bad, 16.0, 5.0, "mul1")
            with self.assertRaises(ValueError):
                convert_exl3.validate_invariants(6.0, bad, 5.0, "mul1")
            with self.assertRaises(ValueError):
                convert_exl3.validate_invariants(6.0, 16.0, bad, "mul1")
            with self.assertRaises(ValueError):
                convert_exl3.validate_invariants(6.0, 16.0, 5.0, "mul1", bits=bad)
            with self.assertRaises(ValueError):
                qwen4_pipeline.validate_qwen4_convert_args(bad, 6.0, 5.0, 16.0, 6.0, 8)
            with self.assertRaises(ValueError):
                qwen4_pipeline.validate_qwen4_convert_args(2.5, bad, 5.0, 16.0, 6.0, 8)

        spec = build_qwen38_27b_spec()
        prior = load_prior(REPO_ROOT / "hybrid_ptq" / "priors" / "qwen3_hybrid.json")
        with self.assertRaises(ValueError):
            vram_compiler.compile_allocation(spec, prior, resident_budget_gb=float("nan"))
        with self.assertRaises(ValueError):
            vram_compiler.compile_allocation(spec, prior, safety_margin_gb=float("nan"))
        with self.assertRaises(ValueError):
            vram_compiler.compile_allocation(spec, prior, safety_margin_gb=-0.01)

    def test_geometry_shapes_rejects_empty_and_wrong_arch_and_cli_defaults_no_fallback(self):
        q3 = Qwen3HybridAdapter()
        q4 = Qwen4MoeAdapter()
        llama_cfg = {"architectures": ["LlamaForCausalLM"], "model_type": "llama"}
        for adapter in (q3, q4):
            with self.assertRaises(ValueError):
                adapter.geometry_shapes({})
            with self.assertRaises(ValueError):
                adapter.geometry_shapes(llama_cfg)

        self.assertFalse(q4.detect(Path("."), {"architectures": ["MyQwen400ForCausalLM"]}))
        self.assertTrue(
            q4.detect(Path("."), {"architectures": ["Qwen4MoeForConditionalGeneration"]})
        )

        a1 = get_adapter(name="qwen3_hybrid")
        a2 = get_adapter(name="qwen3_hybrid")
        a1.n_layers = 999
        self.assertNotEqual(a2.n_layers, 999)

        with tempfile.TemporaryDirectory() as td:
            model_dir = Path(td) / "empty_q3"
            model_dir.mkdir()
            (model_dir / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["Qwen3_5ForConditionalGeneration"],
                        "text_config": {
                            "model_type": "qwen3_5_text",
                            "num_hidden_layers": 64,
                            "hidden_size": 5120,
                        },
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(RuntimeError):
                vram_compiler.main(
                    [
                        "--model-dir",
                        str(model_dir),
                        "--out-recipe",
                        str(Path(td) / "r.yaml"),
                        "--out-json",
                        str(Path(td) / "a.json"),
                    ]
                )
            with self.assertRaises(ValueError):
                vram_compiler.main(
                    [
                        "--geometry-27b",
                        "--model-dir",
                        str(model_dir),
                        "--out-recipe",
                        str(Path(td) / "r.yaml"),
                        "--out-json",
                        str(Path(td) / "a.json"),
                    ]
                )


class TestMoEFrontierSpeedAndPriorValidation(unittest.TestCase):
    def test_qwen4_768_distinct_expert_errors_per_layer_compiles_fast(self):
        spec = build_qwen4_35b_spec()
        prior = load_prior(REPO_ROOT / "hybrid_ptq" / "priors" / "qwen4_moe.json")
        adapter = Qwen4MoeAdapter()
        # Give every single trunk tensor (including all 30,720 routed experts) a distinct error.
        proxy = {
            t.name: {"k": 2.5, "err": 0.01 + 1e-6 * (i + 1)} for i, t in enumerate(spec.trunk())
        }
        t0 = time.perf_counter()
        res = vram_compiler.compile_allocation(
            spec, prior, resident_budget_gb=11.80, proxy_errors=proxy, adapter=adapter
        )
        dt = time.perf_counter() - t0
        self.assertLess(dt, 5.0, f"MoE DP with distinct expert errors took {dt:.2f}s")
        self.assertLessEqual(res["allocation"]["predicted_resident_gb"], 11.80 + 1e-4)

    def test_hostile_priors_and_compiler_guards(self):
        base = load_prior(REPO_ROOT / "hybrid_ptq" / "priors" / "qwen3_hybrid.json")
        with self.assertRaises(ValueError):
            vram_compiler.validate_prior([])  # type: ignore[arg-type]

        bad_gamma = json.loads(json.dumps(base))
        bad_gamma["proxy_error_prior"]["decay_gamma"] = -1.0
        with self.assertRaises(ValueError):
            vram_compiler.validate_prior(bad_gamma)

        bad_role = json.loads(json.dumps(base))
        bad_role["role_weights"]["bogus_role"] = 1.0
        with self.assertRaises(ValueError):
            vram_compiler.validate_prior(bad_role)

        bad_bit = json.loads(json.dumps(base))
        bad_bit["allowed_bits_mid"] = [2.0, 2.7]
        with self.assertRaises(ValueError):
            vram_compiler.validate_prior(bad_bit)

        bad_head = json.loads(json.dumps(base))
        bad_head["allowed_bits"] = [2.0, 2.5, 4.0]
        bad_head["floors"]["head_bits"] = 6.0
        with self.assertRaises(ValueError):
            vram_compiler.validate_prior(bad_head)

        with self.assertRaises(ValueError):
            vram_compiler._allocate_dp([], 1000)
        with self.assertRaises(ValueError):
            vram_compiler._tensor_cost(float("nan"), 4.0, 1.0)
        with self.assertRaises(ValueError):
            vram_compiler._tensor_cost(-0.1, 4.0, 1.0)

        spec = build_qwen38_27b_spec()
        with self.assertRaises(ValueError):
            vram_compiler.compile_allocation(spec, base, proxy_errors={})
        with self.assertRaises(ValueError):
            vram_compiler.compile_allocation(
                spec, base, proxy_errors={spec.trunk()[0].name: {"k": 2.5, "err": 0.01}}
            )

        yml = vram_compiler.recipe_yaml({"lm_head": 6.0, "model.a": 2.5}, include_head=False)
        self.assertNotIn("lm_head", yml)
        self.assertIn("model.a: 2.5", yml)


class TestExportStockAndSafetensorsHardening(unittest.TestCase):
    def test_fold_suh_shape_and_overflow_guards(self):
        with self.assertRaises(ValueError):
            export_stock.fold_suh(torch.ones((2, 2), dtype=torch.float16), torch.ones((2, 2)))
        with self.assertRaises(ValueError):
            export_stock.fold_suh(torch.ones(4, dtype=torch.float16), torch.ones(3))
        with self.assertRaises(ValueError):
            export_stock.fold_suh(
                torch.full((4,), 1000.0, dtype=torch.float16), torch.full((4,), 1e10)
            )

    def test_export_patched_model_preserves_metadata_and_guards_paths(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src"
            src.mkdir()
            save_file(
                {
                    "layer0.svh": torch.ones(4, dtype=torch.float16),
                    "layer0.suh": torch.ones(4, dtype=torch.float16),
                },
                str(src / "model.safetensors"),
                metadata={"format": "pt", "custom_tag": "keep_me"},
            )
            mod = types.SimpleNamespace(
                svh=torch.full((4,), 2.0, dtype=torch.float32),
                suh_mult=torch.full((4,), 3.0, dtype=torch.float32),
            )
            with self.assertRaises(ValueError):
                export_stock.export_patched_model(src, Path(td) / "out_empty", {}, {})
            with self.assertRaises(ValueError):
                export_stock.export_patched_model(src, src / "nested", {"layer0": mod}, {})

            out = Path(td) / "out_ok"
            n = export_stock.export_patched_model(src, out, {"layer0": mod}, {})
            self.assertEqual(n, 2)
            with safe_open(str(out / "model.safetensors"), framework="pt", device="cpu") as sf:
                self.assertEqual(sf.metadata().get("custom_tag"), "keep_me")

            bad_mod = types.SimpleNamespace(
                svh=torch.ones(5, dtype=torch.float32),
                suh_mult=torch.ones(4, dtype=torch.float32),
            )
            with self.assertRaises(ValueError):
                export_stock.export_patched_model(
                    src, Path(td) / "out_bad", {"layer0": bad_mod}, {}
                )

    def test_analyze_exl3_missing_suh_svh_and_ngram_sidecar_params(self):
        with tempfile.TemporaryDirectory() as td:
            d1 = Path(td) / "broken"
            d1.mkdir()
            save_file(
                {"model.layers.0.mlp.up_proj.trellis": torch.zeros((4, 4), dtype=torch.int16)},
                str(d1 / "m.safetensors"),
            )
            with self.assertRaises(ValueError):
                export_stock.analyze_exl3(d1)

            d2 = Path(td) / "sidecar"
            d2.mkdir()
            save_file(
                {
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.trellis": torch.zeros(
                        (16, 8), dtype=torch.int16
                    )
                },
                str(d2 / "ngram_embedding.safetensors"),
                metadata={"rows": "16", "row_dim": "128"},
            )
            acct = export_stock.analyze_exl3(d2)
            self.assertEqual(acct["params_by_group"]["ngram_sidecar"], 16 * 128)

    def test_safetensors_shapes_blocks_traversal_and_conflicting_duplicates(self):
        with tempfile.TemporaryDirectory() as td:
            d_trav = Path(td) / "trav"
            d_trav.mkdir()
            (d_trav / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"a.weight": "../escape.safetensors"}}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                read_safetensors_shapes(d_trav)

            d_dup = Path(td) / "dup"
            d_dup.mkdir()
            save_file({"w.weight": torch.zeros((4, 4))}, str(d_dup / "a.safetensors"))
            save_file({"w.weight": torch.zeros((4, 8))}, str(d_dup / "b.safetensors"))
            with self.assertRaises(ValueError):
                read_safetensors_shapes(d_dup)


class TestAcceptGateAndPriors(unittest.TestCase):
    def test_strict_gate_rejects_nan_negative_empty_domains_and_restores_orig(self):
        before = {
            "pooled": {"mean": 0.10, "p99_9": 2.0, "max": 4.0, "top1": 0.90},
            "domains": {"code": {"mean": 0.10}},
        }
        after_nan = {
            "pooled": {"mean": float("nan"), "p99_9": 1.9, "max": 3.9, "top1": 0.91},
            "domains": {"code": {"mean": 0.09}},
        }
        self.assertFalse(accept_gate.strict_gate(before, after_nan)["passed"])

        after_neg = {
            "pooled": {"mean": -0.01, "p99_9": 1.9, "max": 3.9, "top1": 0.91},
            "domains": {"code": {"mean": 0.09}},
        }
        self.assertFalse(accept_gate.strict_gate(before, after_neg)["passed"])

        before_empty_dom = {"pooled": before["pooled"], "domains": {}}
        self.assertFalse(accept_gate.strict_gate(before_empty_dom, before_empty_dom)["passed"])

        after_missing_top1 = {
            "pooled": {"mean": 0.08, "p99_9": 1.9, "max": 3.9, "top1": None},
            "domains": {"code": {"mean": 0.08}},
        }
        self.assertFalse(accept_gate.strict_gate(before, after_missing_top1)["passed"])

        orig = {"svh": {"a": torch.ones(2)}, "suh_mult": {}, "norms": {}}
        trained = {"svh": {"a": torch.full((2,), 2.0)}, "suh_mult": {}, "norms": {}}
        applied = []
        with self.assertRaises(ValueError):
            accept_gate.select_alpha_with_fallback(
                lambda: before, lambda p: applied.append(p), orig, trained, before, alphas=()
            )
        res = accept_gate.select_alpha_with_fallback(
            lambda: before,
            lambda p: applied.append(p["svh"]["a"].clone()),
            orig,
            trained,
            before,
            alphas=(1.0, 0.5),
        )
        self.assertFalse(res["passed"])
        self.assertTrue(torch.equal(applied[-1], orig["svh"]["a"]))

        for name in ("qwen3_hybrid.json", "qwen4_moe.json"):
            p = load_prior(REPO_ROOT / "hybrid_ptq" / "priors" / name)
            self.assertEqual(p["recovery"]["gate"]["gate_min_rel_drop"], 0.005)


class TestTempIsolationAndMiscGuards(unittest.TestCase):
    def test_streaming_loader_and_atomic_write_and_ngram_ok(self):
        with tempfile.TemporaryDirectory() as td:
            sentinel = Path(td) / "keep.txt"
            sentinel.write_text("precious", encoding="utf-8")
            loader = calibrate.StreamingHessianLoader(tmp_dir=td)
            self.assertNotEqual(Path(loader.tmp_dir).resolve(), Path(td).resolve())
            loader.clear_layer()
            loader.close()
            self.assertTrue(sentinel.exists())

            out_f = Path(td) / "atomic.json"
            atomic_io.atomic_write_text(out_f, '{"ok": true}')
            self.assertEqual(json.loads(out_f.read_text(encoding="utf-8")), {"ok": True})

            # Truncated ngram file rejected
            bad_ng = Path(td) / "ngram_embedding.safetensors"
            hdr = json.dumps(
                {
                    "__metadata__": {"format": "exl3_ngram_trellis", "K": "8"},
                    "p.trellis": {"dtype": "I16", "shape": [1024], "data_offsets": [0, 2048]},
                }
            ).encode("utf-8")
            bad_ng.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 1024)
            self.assertFalse(qwen4_pipeline._ngram_file_ok(bad_ng, "p"))

    def test_select_segments_enforces_max_tokens_on_first_segment(self):
        payload = {"seg_lens": [500, 100], "seg_domains": ["code", "prose"]}
        self.assertEqual(qwen4_targets.select_segments(payload, max_tokens=200), [1])
        self.assertEqual(qwen4_targets.select_segments(payload, max_tokens=50), [])

    def test_kld_and_trainer_zero_token_and_nan_guards(self):
        with self.assertRaises(ValueError):
            onq_trainer.kld_summary(torch.zeros(0))
        with self.assertRaises(ValueError):
            onq_trainer.kld_summary(torch.tensor([0.1, float("nan")]))
        with self.assertRaises(FileNotFoundError):
            kld_utils.load_score_module("/nonexistent/score.py")

        class FakeRef:
            docs = [{"row0": 0, "tokens": 4, "score_from": 1}]
            gen = np.zeros(2, dtype=np.uint8)

        with self.assertRaises(ValueError):
            kld_utils.score_docs_kld(None, None, FakeRef(), [0], None)

    def test_qwen4_parity_rejects_nan_logits(self):
        class FakeUnit:
            out_features = 8

            def forward_unit(self, x):
                return torch.full((x.shape[0], 8), float("nan"))

        class FakeStudent(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = types.SimpleNamespace(vocab_size=8)

        lm_head = types.SimpleNamespace(
            unit_layer=FakeUnit(),
            suh_mult=torch.ones(4),
            svh=torch.ones(8),
        )
        with mock.patch.object(
            qwen4_onq, "hidden_from_ids_qwen4", lambda s, ids, device="cpu": torch.ones((4, 4))
        ):
            with self.assertRaises(ValueError):
                qwen4_onq.parity_check_student_qwen4(
                    FakeStudent(),
                    {"lm_head": lm_head},
                    torch.arange(4),
                    torch.zeros((4, 8)),
                    device="cpu",
                )

    def test_eval_suite_validators_and_scorers(self):
        args = types.SimpleNamespace(
            tasks="ppl,bogus",
            model_dir=".",
            label=None,
            eval_dir=".",
            parity_hf=None,
        )
        with self.assertRaises(ValueError):
            eval_suite.run_tasks(args)

        args_parity = types.SimpleNamespace(
            tasks="parity",
            model_dir=".",
            label=None,
            eval_dir=".",
            parity_hf=None,
        )
        with self.assertRaises(ValueError):
            eval_suite.run_tasks(args_parity)

        with self.assertRaises(ValueError):
            eval_suite.load_exl3(".", kv_bits=6)

        # render_chat TypeError fallback when enable_thinking is unsupported
        class LegacyHFTok:
            def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=False):
                return msgs[0]["content"] + " ->"

        tok = types.SimpleNamespace(hf_tokenizer=LegacyHFTok())
        self.assertEqual(eval_suite.render_chat(tok, "hi"), "hi ->")

        # Scorer unit checks
        self.assertEqual(eval_suite.score_micro("42", "Answer: 42"), (True, True))
        self.assertEqual(eval_suite.score_micro("42", "142"), (True, False))
        self.assertEqual(eval_suite.extract_final_number("work #### $1,234.5"), "1234.5")
        self.assertEqual(eval_suite.extract_python_candidate("```python\n[1, 2]\n```"), "[1, 2]")
        self.assertTrue(
            eval_suite.score_cap_item({"kind": "gsm8k", "expected": "42"}, "#### 42")[0]
        )
        self.assertTrue(
            eval_suite.score_cap_item({"kind": "python", "expected": "hello"}, "`hello`.")[0]
        )


if __name__ == "__main__":
    unittest.main()
