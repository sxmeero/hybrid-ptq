"""Regression tests for pre-GPU audit fixes (real HF 5.x Qwen4Exp/Qwen3.5, pipelines, lockbox, OS)."""

from __future__ import annotations

import os
import stat
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import torch
import yaml

from hybrid_ptq.adapters import get_adapter, load_prior
from hybrid_ptq.adapters.qwen3_hybrid import build_qwen38_27b_spec
from hybrid_ptq.adapters.qwen4_moe import build_qwen4_35b_spec
from hybrid_ptq.core import (
    accept_gate,
    atomic_io,
    calib_builder,
    convert_exl3,
    eval_suite,
    export_stock,
    fp32_state,
    hout_diag,
    onq_trainer,
    qwen4_onq,
    qwen4_pipeline,
    tbptt_cache,
    vram_compiler,
)
from hybrid_ptq.qa import runner as qa_runner

REPO_ROOT = Path(__file__).resolve().parents[2]
PRIORS_DIR = Path(__file__).resolve().parents[1] / "priors"


def _make_tiny_qwen4_config():
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    return Qwen4ExpTextConfig(
        vocab_size=256,
        ple_vocab_size=256,
        eos_token_id=1,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_hidden_layers=4,
        layer_types=[
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "indexed_attention",
        ],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        num_experts=4,
        num_experts_per_tok=2,
        ple_layer_ids=[2],
        ple_embed_dim=16,
        ple_kv_proj_dim=16,
        ple_ngram_enabled=True,
        ngram_vocab_size=64,
        indexer_compress_ratio=4,
        indexer_n_heads=2,
        indexer_head_dim=16,
        indexer_kv_heads=1,
        indexer_budget=4,
    )


class TestRealHFTbpttAndHoutDiag(unittest.TestCase):
    def test_real_qwen4exp_two_chunk_and_unaligned_tail_parity_with_checkpointing(self) -> None:
        try:
            from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM
        except ImportError:
            self.skipTest("transformers with Qwen4Exp not installed")

        torch.manual_seed(0)
        cfg = _make_tiny_qwen4_config()
        model = Qwen4ExpForCausalLM(cfg).eval()
        ids = torch.randint(2, 200, (1, 10))  # 4 + 4 + 2 (unaligned QSA tail)

        with torch.no_grad():
            ref_h = model.model(input_ids=ids, use_cache=False).last_hidden_state

        with torch.no_grad():
            o0 = model.model(input_ids=ids[:, :4], use_cache=True)
            cache0 = getattr(o0, "cache", None) or o0.past_key_values
            cache0.layers[0].recurrent_states[0] = cache0.layers[0].recurrent_states[0].bfloat16()
            n_cast = fp32_state.cast_recurrent_to_fp32(cache0)
            self.assertGreaterEqual(n_cast, 1)
            self.assertEqual(cache0.layers[0].recurrent_states[0].dtype, torch.float32)

            snap0 = tbptt_cache.snapshot_from_hf_cache(
                cache0,
                past_len=4,
                trailing_input_ids=ids[:, :4],
                ple_context_len=2,
                indexer_compress_ratio=4,
            )
            self.assertEqual(sorted(snap0.recurrent_states), [0, 1, 2])
            self.assertIn((1, 1), snap0.extra_conv_states)
            self.assertIn((1, 2), snap0.extra_conv_states)
            # Transformers 5.24 populates indexer_position_ids; 5.26+ populates compressed_states (indexer_key_cache).
            self.assertTrue(
                (3 in snap0.indexer_position_ids) or (3 in snap0.indexer_key_cache),
                f"missing QSA indexer state: pos={snap0.indexer_position_ids.keys()} keys={snap0.indexer_key_cache.keys()}",
            )

        if hasattr(model, "activation_checkpointing_enable"):
            model.activation_checkpointing_enable(
                activation_checkpointing_kwargs={"use_reentrant": False}
            )
        else:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        model.train()
        sc1 = tbptt_cache.SnapshotHybridCache(
            snap0.clone_detached(), chunk_len=4, enforce_qsa_alignment=True
        )
        emb1 = model.model.embed_tokens(ids[:, 4:8]).detach().requires_grad_(True)
        with tbptt_cache.allow_snapshot_cache_with_checkpointing(model):
            out1 = model.model(
                inputs_embeds=emb1, ple_input_ids=ids[:, 4:8], cache=sc1, use_cache=False
            )
        diff1 = (out1.last_hidden_state - ref_h[:, 4:8]).abs().max().item()
        self.assertLess(diff1, 1e-4)
        out1.last_hidden_state.sum().backward()
        sc1.assert_snapshot_unchanged()
        self.assertIsNotNone(emb1.grad)
        self.assertTrue(torch.isfinite(emb1.grad).all().item())

        # Advance prefix to 8 tokens and verify unaligned final tail chunk (length 2).
        model.eval()
        with torch.no_grad():
            o1 = model.model(input_ids=ids[:, 4:8], cache=cache0, use_cache=True)
            cache1 = getattr(o1, "cache", None) or o1.past_key_values
            snap1 = tbptt_cache.snapshot_from_hf_cache(
                cache1,
                past_len=8,
                trailing_input_ids=ids[:, :8],
                ple_context_len=2,
                indexer_compress_ratio=4,
            )
        model.train()
        sc2 = tbptt_cache.SnapshotHybridCache(
            snap1.clone_detached(),
            chunk_len=2,
            enforce_qsa_alignment=True,
            allow_unaligned_final_chunk=True,
        )
        emb2 = model.model.embed_tokens(ids[:, 8:10]).detach().requires_grad_(True)
        with tbptt_cache.allow_snapshot_cache_with_checkpointing(model):
            out2 = model.model(
                inputs_embeds=emb2, ple_input_ids=ids[:, 8:10], cache=sc2, use_cache=False
            )
        diff2 = (out2.last_hidden_state - ref_h[:, 8:10]).abs().max().item()
        self.assertLess(diff2, 1e-4)
        out2.last_hidden_state.sum().backward()
        sc2.assert_snapshot_unchanged()

    def test_real_official_qwen4moe_tbptt_and_hout_capture(self) -> None:
        try:
            from safetensors.torch import save_file
            from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
            from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM
        except ImportError:
            self.skipTest("transformers>=5.26 with Qwen4Moe not installed")

        torch.manual_seed(1)
        cfg = Qwen4MoeTextConfig(
            vocab_size=256,
            ple_vocab_size=256,
            eos_token_id=1,
            hidden_size=32,
            intermediate_size=64,
            moe_intermediate_size=32,
            shared_expert_intermediate_size=32,
            num_hidden_layers=4,
            layer_types=[
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "indexed_attention",
            ],
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            num_experts=4,
            num_experts_per_tok=2,
            ple_layer_ids=[2],
            ple_embed_dim=16,
            ple_kv_proj_dim=16,
            ple_ngram_enabled=True,
            ngram_vocab_size=64,
            indexer_compress_ratio=4,
            indexer_n_heads=2,
            indexer_head_dim=16,
            indexer_kv_heads=1,
            indexer_budget=4,
        )
        model = Qwen4MoeForCausalLM(cfg).eval()
        ids = torch.randint(2, 200, (1, 10))
        with torch.no_grad():
            ref_h = model.model(input_ids=ids, use_cache=False).last_hidden_state
            o0 = model.model(input_ids=ids[:, :4], use_cache=True)
            cache0 = getattr(o0, "cache", None) or o0.past_key_values
            snap0 = tbptt_cache.snapshot_from_hf_cache(
                cache0,
                past_len=4,
                trailing_input_ids=ids[:, :4],
                ple_context_len=2,
                indexer_compress_ratio=4,
            )
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
        sc1 = tbptt_cache.SnapshotHybridCache(
            snap0.clone_detached(), chunk_len=4, enforce_qsa_alignment=True
        )
        emb1 = model.model.embed_tokens(ids[:, 4:8]).detach().requires_grad_(True)
        with tbptt_cache.allow_snapshot_cache_with_checkpointing(model):
            out1 = model.model(
                inputs_embeds=emb1, ple_input_ids=ids[:, 4:8], cache=sc1, use_cache=False
            )
        self.assertLess((out1.last_hidden_state - ref_h[:, 4:8]).abs().max().item(), 1e-4)
        out1.last_hidden_state.sum().backward()
        sc1.assert_snapshot_unchanged()

        model.eval()
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            cal = tdp / "cal.safetensors"
            save_file({"input_ids": torch.randint(2, 120, (2, 8), dtype=torch.int64)}, str(cal))
            model.save_pretrained(str(tdp / "q4m_hf"), safe_serialization=True)
            man = hout_diag.capture_hout_diag_from_hf(
                tdp / "q4m_hf",
                cal,
                tdp / "q4m_hout",
                micro_batch_rows=2,
                seq_len=8,
                n_samples=2,
                device="cpu",
            )
            keys = set(man["keys"])
            self.assertIn("lm_head", keys)
            self.assertEqual(len([k for k in keys if ".mlp.experts." in k]), 4 * 4 * 3)
            self.assertFalse(man["validation"]["has_hin"])

    def test_real_qwen4exp_and_qwen35_vlm_streaming_hout_capture(self) -> None:
        try:
            from safetensors.torch import save_file
            from transformers.models.qwen3_5.configuration_qwen3_5 import (
                Qwen3_5Config,
                Qwen3_5TextConfig,
            )
            from transformers.models.qwen3_5.modeling_qwen3_5 import (
                Qwen3_5ForConditionalGeneration,
            )
            from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM
        except ImportError:
            self.skipTest("transformers with Qwen4Exp/Qwen3_5 not installed")

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            cal = tdp / "cal.safetensors"
            save_file({"input_ids": torch.randint(2, 120, (2, 8), dtype=torch.int64)}, str(cal))

            q4_dir = tdp / "q4_hf"
            q4_out = tdp / "q4_hout"
            Qwen4ExpForCausalLM(_make_tiny_qwen4_config()).eval().save_pretrained(
                str(q4_dir), safe_serialization=True
            )
            man4 = hout_diag.capture_hout_diag_from_hf(
                q4_dir, cal, q4_out, micro_batch_rows=2, seq_len=8, n_samples=2, device="cpu"
            )
            keys4 = set(man4["keys"])
            self.assertIn("lm_head", keys4)
            self.assertEqual(len([k for k in keys4 if ".mlp.experts." in k]), 4 * 4 * 3)
            self.assertTrue(any(k.endswith(".ple.key_proj") for k in keys4))
            self.assertTrue(any(k.endswith(".ple.value_proj") for k in keys4))
            self.assertFalse(man4["validation"]["has_hin"])
            with self.assertRaises(ValueError):
                hout_diag.validate_hout_dir(q4_out, required_keys=["nonexistent.key"])

            q3_dir = tdp / "q3_vlm"
            q3_out = tdp / "q3_hout"
            tcfg = Qwen3_5TextConfig(
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                layer_types=["linear_attention", "full_attention"],
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=16,
                linear_num_key_heads=2,
                linear_num_value_heads=2,
                linear_key_head_dim=16,
                linear_value_head_dim=16,
                vocab_size=256,
            )
            vcfg = Qwen3_5Config(
                text_config=tcfg.to_dict(),
                vision_config={
                    "depth": 1,
                    "hidden_size": 16,
                    "intermediate_size": 32,
                    "num_heads": 2,
                    "out_hidden_size": 32,
                    "patch_size": 14,
                    "spatial_merge_size": 2,
                },
            )
            Qwen3_5ForConditionalGeneration(vcfg).eval().save_pretrained(
                str(q3_dir), safe_serialization=True
            )
            man3 = hout_diag.capture_hout_diag_from_hf(
                q3_dir, cal, q3_out, micro_batch_rows=2, seq_len=8, n_samples=2, device="cpu"
            )
            keys3 = set(man3["keys"])
            self.assertIn("lm_head", keys3)
            self.assertTrue(any(k.startswith("model.language_model.layers.0.") for k in keys3))
            self.assertFalse(any(k.startswith("model.layers.") for k in keys3))

    def test_dry_run_exposes_full_cpu_load_vs_streaming(self) -> None:
        est = hout_diag.estimate_hout_capture_memory(
            n_layers=40,
            hidden_size=2048,
            seq_len=2048,
            micro_batch_rows=8,
            n_streams=4,
            max_layer_params=822_000_000,
            n_experts=256,
            expert_inter=512,
        )
        self.assertGreater(est["full_cpu_load_host_gb"], 60.0)
        self.assertFalse(est["fits_full_cpu_load"])
        self.assertTrue(est["fits_24gb"])


class TestLockboxGateTrainerAndConversionFixes(unittest.TestCase):
    def test_resolve_device_vram_gb_uses_gib_for_24gib_card(self) -> None:
        fake_props = types.SimpleNamespace(total_memory=24 * 1024**3)
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "get_device_properties", return_value=fake_props),
        ):
            vram = onq_trainer.resolve_device_vram_gb("cuda:0", "auto")
        self.assertAlmostEqual(vram, 24.0, places=4)
        with self.assertRaises(ValueError):
            tbptt_cache.plan_tbptt_chunks(8192, chunk_len=8192, device_vram_gb=vram)

    def test_lockbox_rejects_content_hash_overlap_and_failed_selection_gate(self) -> None:
        sel_before = [
            {
                "doc_id": "sel:0",
                "domain": "prose",
                "tokens": 100,
                "kl_sum": 10.0,
                "content_sha256": "abc123",
            }
        ]
        lock_before_dup = [
            {
                "doc_id": "lockbox:0",
                "domain": "prose",
                "tokens": 100,
                "kl_sum": 10.0,
                "content_sha256": "abc123",
            }
        ]
        cands = [
            {
                "label": "c0",
                "selection_docs_after": [
                    {
                        "doc_id": "sel:0",
                        "domain": "prose",
                        "tokens": 100,
                        "kl_sum": 8.0,
                        "content_sha256": "abc123",
                    }
                ],
                "selection_gate": {"passed": True},
            }
        ]
        with self.assertRaisesRegex(ValueError, "content_sha256"):
            accept_gate.select_winner_then_lockbox(
                cands,
                sel_before,
                lock_before_dup,
                lambda _c: (lock_before_dup, 1.0),
                before_lockbox_p999=1.0,
            )

        # Failed selection_gate must NEVER call lockbox or pass!
        lock_before_disjoint = [
            {
                "doc_id": "lockbox:0",
                "domain": "prose",
                "tokens": 100,
                "kl_sum": 10.0,
                "content_sha256": "zzz999",
            }
        ]
        called = {"n": 0}

        def _lb_fn(_c):
            called["n"] += 1
            return ([{"doc_id": "lockbox:0", "domain": "prose", "tokens": 100, "kl_sum": 5.0}], 0.5)

        cands_fail = [{**cands[0], "selection_gate": {"passed": False}}]
        res = accept_gate.select_winner_then_lockbox(
            cands_fail, sel_before, lock_before_disjoint, _lb_fn, before_lockbox_p999=1.0
        )
        self.assertFalse(res["passed"])
        self.assertEqual(called["n"], 0)
        self.assertIsNone(res["lockbox_gate"])

    def test_qwen4_truncate_eval_segments_filters_zero_mask(self) -> None:
        seg_zero = {
            "input_ids": torch.arange(16),
            "idx": torch.zeros((16, 4), dtype=torch.long),
            "logp": torch.zeros((16, 4)),
            "tail": torch.zeros(16),
            "gen_mask": torch.tensor([False] * 10 + [True] * 6),
        }
        seg_ok = {
            "input_ids": torch.arange(16),
            "idx": torch.zeros((16, 4), dtype=torch.long),
            "logp": torch.zeros((16, 4)),
            "tail": torch.zeros(16),
            "gen_mask": torch.tensor([True] * 16),
        }
        kept = qwen4_onq._truncate_eval_segments([seg_zero, seg_ok], seq_cap=8)
        self.assertEqual(len(kept), 1)

    def test_numeric_validation_in_gate_and_recover_config(self) -> None:
        base = {
            "pooled": {"mean": 0.1, "p99_9": 1.0, "max": 2.0, "top1": 0.9},
            "domains": {"d": {"mean": 0.1}},
        }
        with self.assertRaises(ValueError):
            accept_gate.strict_gate(base, base, p99_9_tol=float("inf"))
        with self.assertRaises(ValueError):
            accept_gate.strict_gate(base, base, domain_regression_tol=float("nan"))
        with self.assertRaises(ValueError):
            onq_trainer.RecoverConfig(grad_accum=0).validate()
        with self.assertRaises(ValueError):
            onq_trainer.RecoverConfig(lm_head_chunk=-1).validate()
        with self.assertRaises(ValueError):
            onq_trainer.RecoverConfig(lr_norm=float("nan")).validate()
        with self.assertRaises(ValueError):
            onq_trainer.RecoverConfig(warmup_frac=float("nan")).validate()

    def test_raw_padded_vocab_error_message_not_contradictory(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            onq_trainer._check_teacher_vocab_alignment(
                {"valid_vocab": 248077}, None, "calib_train", raw_padded=True
            )
        self.assertIn("omit --raw-padded-vocab", str(ctx.exception))

    def test_ple_quant_patch_disables_fused_fast_path_during_capture(self) -> None:
        seen_quant_types: list[tuple[object, object]] = []

        class _FakeProj:
            def __init__(self, qt: str):
                self.quant_type = qt

        class _FakePLELayer:
            def __init__(self, qmap=None):
                self.qmap = qmap
                self.key_proj = _FakeProj("fp16")
                self.value_proj = _FakeProj("fp16")

            def forward_streams(self, streams, token_history, params, conv_state=None):
                seen_quant_types.append((self.key_proj.quant_type, self.value_proj.quant_type))
                return streams, conv_state

        fake_mod = types.ModuleType("exllamav3.architecture.qwen4_exp")
        fake_mod.PLELayer = _FakePLELayer
        fake_arch = types.ModuleType("exllamav3.architecture")
        fake_arch.qwen4_exp = fake_mod
        fake_root = types.ModuleType("exllamav3")
        fake_root.architecture = fake_arch
        with mock.patch.dict(
            sys.modules,
            {
                "exllamav3": fake_root,
                "exllamav3.architecture": fake_arch,
                "exllamav3.architecture.qwen4_exp": fake_mod,
            },
        ):
            with qwen4_pipeline.qwen4_ple_quant_patch():
                ple = fake_mod.PLELayer()
                self.assertEqual(ple.qmap, "block.ple")
                ple.forward_streams(None, None, {"capture": {}})
                self.assertEqual(ple.key_proj.quant_type, "fp16")
                self.assertEqual(ple.value_proj.quant_type, "fp16")
                ple.forward_streams(None, None, {})
        self.assertEqual(seen_quant_types, [(None, None), ("fp16", "fp16")])

    def test_qwen4_pipeline_version_floor_and_convert_exl3_guards(self) -> None:
        with mock.patch.object(
            convert_exl3,
            "check_exllamav3_api",
            return_value={"version": "1.7.5", "version_mismatch": True},
        ):
            with self.assertRaises(RuntimeError):
                qwen4_pipeline._require_exllamav3_floor()
        with mock.patch.object(
            convert_exl3, "check_exllamav3_api", return_value={"version": "1.8.0"}
        ):
            info = qwen4_pipeline._require_exllamav3_floor()
            self.assertEqual(info["version"], "1.8.0")

        with self.assertRaises(ValueError):
            convert_exl3.build_convert_argv(
                "hf", "w", "o", 2.5, None, out_scales="yaqa", precomputed_hessians=True
            )
        with self.assertRaises(ValueError):
            convert_exl3.build_convert_argv(
                "hf", "w", "o", 2.5, None, extra=["-mae", "0.05"], precomputed_hessians=True
            )
        with self.assertRaises(ValueError):
            qwen4_pipeline.build_convert_qwen4_argv(
                "hf",
                "o",
                "w",
                "r.yaml",
                2.5,
                hessian_mode="precomputed",
                probe_dir="p",
                out_scales="yaqa",
            )

    def test_verify_stock_load_raises_runtime_error_not_assertion_error(self) -> None:
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as td:
            save_file({"custom.illegal_key": torch.zeros(2)}, str(Path(td) / "model.safetensors"))
            fake_exl3 = types.ModuleType("exllamav3")
            fake_exl3.Config = object
            fake_exl3.Model = object
            with mock.patch.dict(sys.modules, {"exllamav3": fake_exl3}):
                with self.assertRaises(RuntimeError):
                    export_stock.verify_stock_load(td, test_forward=False)


class TestPortabilityCompilerRecipeAndCalibFixes(unittest.TestCase):
    def test_safe_rmtree_ignore_errors_true_clears_readonly_files(self) -> None:
        tmp_d = Path(tempfile.mkdtemp())
        ro_f = tmp_d / "ro.safetensors"
        ro_f.write_bytes(b"1234")
        os.chmod(ro_f, stat.S_IREAD)
        atomic_io.safe_rmtree(tmp_d, ignore_errors=True)
        self.assertFalse(tmp_d.exists())

    def test_golden_valid_vocab_raises_on_corrupt_kld_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "kld.json").write_text("{corrupt", encoding="utf-8")
            with self.assertRaises(ValueError):
                eval_suite._golden_valid_vocab(td, None, False)

    def test_qa_unknown_host_ram_skips_ple_ram_parity_conservatively(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "no_meminfo"
            self.assertIsNone(qa_runner._available_host_ram_gib(missing))

    def test_compile_allocation_auto_upgrades_27b_and_couples_nonuniform_moe(self) -> None:
        s27 = build_qwen38_27b_spec()
        ad27 = get_adapter(name="qwen3_hybrid")
        pr27 = load_prior(PRIORS_DIR / "qwen3_hybrid.json")
        res12 = vram_compiler.compile_allocation(s27, pr27, resident_budget_gb=12.0, adapter=ad27)
        self.assertGreater(res12["allocation"]["predicted_resident_gb"], 11.5)

        q4_spec = build_qwen4_35b_spec()
        q4_ad = get_adapter(name="qwen4_moe")
        q4_pr = load_prior(PRIORS_DIR / "qwen4_moe.json")
        # Committed Qwen4 recipe must have 0 mixed MoE layers and 0 gate!=up mismatches.
        rec = yaml.safe_load(
            (REPO_ROOT / "recipes" / "qwen4-35b-a3b-11.80gb.yaml").read_text(encoding="utf-8")
        )["tensors"]
        audit = vram_compiler._audit_super_tensors(q4_ad.super_tensor_groups(q4_spec, q4_pr), rec)
        self.assertEqual(audit["mixed_moe_layers"], 0)
        self.assertEqual(audit["gate_up_mismatches"], 0)

        # Non-uniform custom prior still couples same-expert gate_proj == up_proj.
        pr_nu = dict(q4_pr)
        pr_nu["uniform_per_layer_roles"] = []
        sg_nu = q4_ad.super_tensor_groups(q4_spec, pr_nu)
        layers_nu, _gm, _ = vram_compiler._build_grouped_dp_layers(
            q4_spec, pr_nu, sg_nu, None, q4_ad, None, 6.0, False, None
        )
        groups_l0 = vram_compiler._group_tensors(layers_nu[0])
        coupled_pairs = [
            u
            for units, _opts in groups_l0
            for u in units
            if len(u) == 2 and u[0].role == "moe_expert"
        ]
        self.assertEqual(len(coupled_pairs), 256)

    def test_calib_builder_packs_short_public_docs_for_long_fraction(self) -> None:
        short_docs = [
            {"input_ids": list(range(i * 100, i * 100 + 200)), "domain": "wikitext", "source": "wt"}
            for i in range(400)
        ]
        packed = calib_builder._pack_short_docs_for_long_budget(
            short_docs,
            min_long_fraction=0.25,
            long_token_threshold=2051,
            n_needed_docs=24,
            max_packed_tokens=4096,
        )
        long_cnt = sum(1 for d in packed if len(d["input_ids"]) >= 2051)
        self.assertGreaterEqual(long_cnt, 6)

    def test_residual_polish_precomputed_yaqa_legacy_vocab_warn_and_vram_nan(self) -> None:
        # 1. Precomputed Qwen4 rejects --out_scales yaqa even when hout_dir is passed.
        with mock.patch.object(qwen4_pipeline, "_require_exllamav3_floor", return_value="1.8.0"):
            with mock.patch.dict(
                sys.modules,
                {
                    "exllamav3": types.SimpleNamespace(__version__="1.8.0"),
                    "exllamav3.conversion": types.SimpleNamespace(
                        convert_model=types.SimpleNamespace()
                    ),
                    "exllamav3.conversion.convert_model": types.SimpleNamespace(),
                },
            ):
                with self.assertRaisesRegex(ValueError, "hessian_mode='precomputed'"):
                    qwen4_pipeline.convert_qwen4(
                        hf_dir="hf",
                        out_dir="out",
                        work_dir="work",
                        recipe="rec.yaml",
                        hessian_store="hstore",
                        hessian_mode="precomputed",
                        out_scales="yaqa",
                        hout_dir="some_hout_dir",
                    )

        # 2. Legacy payload missing valid_vocab logs an explicit warning.
        logged: list[str] = []
        with mock.patch.object(
            onq_trainer, "log", side_effect=lambda msg, *_a, **_kw: logged.append(msg)
        ):
            onq_trainer._check_teacher_vocab_alignment({}, 248077, "calib_eval", raw_padded=False)
        self.assertTrue(any("omits 'valid_vocab'" in m for m in logged), logged)

        # 3. plan_tbptt_chunks rejects NaN/Inf device_vram_gb.
        for bad_vram in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                tbptt_cache.plan_tbptt_chunks(4096, chunk_len=2048, device_vram_gb=bad_vram)


if __name__ == "__main__":
    unittest.main()
