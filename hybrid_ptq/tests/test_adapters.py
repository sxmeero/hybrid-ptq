"""CPU unit tests for adapters (Qwen3 hybrid role taxonomy + safetensors auto-shapes)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from hybrid_ptq.adapters import get_adapter
from hybrid_ptq.adapters.qwen3_hybrid import Qwen3HybridAdapter, build_qwen38_27b_spec
from hybrid_ptq.adapters.qwen4_moe import Qwen4MoeAdapter, build_qwen4_35b_spec


class TestQwen3HybridAdapter(unittest.TestCase):
    def setUp(self):
        self.ad = Qwen3HybridAdapter()

    def test_role_taxonomy(self):
        cases = {
            "model.language_model.layers.0.linear_attn.in_proj_qkv": "ssm_in",
            "model.language_model.layers.0.linear_attn.in_proj_z": "ssm_gate",
            "model.language_model.layers.0.linear_attn.out_proj": "ssm_out",
            "model.language_model.layers.3.self_attn.k_proj": "attn_kv",
            "model.language_model.layers.3.self_attn.v_proj": "attn_kv",
            "model.language_model.layers.3.self_attn.q_proj": "attn_qo",
            "model.language_model.layers.3.self_attn.o_proj": "attn_qo",
            "model.language_model.layers.0.mlp.up_proj": "mlp_up_gate",
            "model.language_model.layers.0.mlp.gate_proj": "mlp_up_gate",
            "model.language_model.layers.0.mlp.down_proj": "mlp_down",
            "lm_head": "vocab_out",
            "mtp.fc": "mtp",
            "mtp.layers.0.mlp.down_proj": "mtp",
            "model.visual.blocks.0.attn.q_proj": "vision",
            "model.language_model.embed_tokens": "embed",
            "model.language_model.layers.0.linear_attn.A_log": "fp32_guard",
            "model.language_model.layers.0.linear_attn.dt_bias": "fp32_guard",
            "model.language_model.layers.0.linear_attn.in_proj_a": "fp16_guard",
            "model.language_model.layers.0.linear_attn.in_proj_b": "fp16_guard",
            "model.language_model.layers.0.linear_attn.conv1d": "fp16_guard",
            "model.language_model.layers.0.linear_attn.conv1d.weight": "fp16_guard",
            "model.language_model.layers.0.input_layernorm.weight": "norm",
        }
        for k, role in cases.items():
            self.assertEqual(self.ad.role_of(k), role, k)

    def test_normalize_hf_keys(self):
        self.assertEqual(
            self.ad.normalize_key("model.layers.12.mlp.up_proj"),
            "model.language_model.layers.12.mlp.up_proj",
        )
        self.assertEqual(
            self.ad.normalize_key("model.language_model.layers.12.mlp.up_proj"),
            "model.language_model.layers.12.mlp.up_proj",
        )
        self.assertEqual(self.ad.normalize_key("lm_head"), "lm_head")

    def test_layer_depth_edge(self):
        self.assertEqual(self.ad.layer_of("model.language_model.layers.37.mlp.down_proj"), 37)
        self.assertIsNone(self.ad.layer_of("lm_head"))
        self.ad.n_layers = 64
        self.assertAlmostEqual(self.ad.depth_u(0), 0.0, places=6)
        self.assertAlmostEqual(self.ad.depth_u(63), 1.0, places=6)
        self.assertTrue(self.ad.is_edge_layer(0))
        self.assertTrue(self.ad.is_edge_layer(4))
        self.assertFalse(self.ad.is_edge_layer(5))
        self.assertTrue(self.ad.is_edge_layer(59))
        self.assertTrue(self.ad.is_edge_layer(63))

    def test_geometry_27b_exact_params(self):
        spec = build_qwen38_27b_spec()
        self.assertEqual(spec.n_layers, 64)
        self.assertEqual(spec.hidden_size, 5120)
        trunk = spec.trunk()
        self.assertEqual(len(trunk), 400)
        # 400 quantized linears; accounting text_trunk additionally holds ~26.2M non-linear params
        self.assertEqual(sum(t.params for t in trunk), 24_326_963_200)
        self.assertEqual(spec.head().params, 248_320 * 5120)
        self.assertEqual(spec.embed().params, 248_320 * 5120)
        # 48 GDN layers * 6 linears + 16 attention layers * 7 linears = 400
        roles = {}
        for t in trunk:
            roles[t.role] = roles.get(t.role, 0) + 1
        self.assertEqual(roles["ssm_in"], 48)
        self.assertEqual(roles["attn_kv"], 32)
        self.assertEqual(roles["mlp_up_gate"], 128)
        self.assertEqual(roles["mlp_down"], 64)

    def test_layer_types_override_geometry(self):
        n = 64
        hidden = 5120
        layer_types = ["full_attention" if i % 2 == 0 else "linear_attention" for i in range(n)]
        shapes = self.ad.geometry_shapes(
            {
                "text_config": {
                    "num_hidden_layers": n,
                    "hidden_size": hidden,
                    "layer_types": layer_types,
                }
            }
        )
        attn_layers = [
            i for i in range(n) if f"model.language_model.layers.{i}.self_attn.q_proj" in shapes
        ]
        self.assertEqual(len(attn_layers), 32)
        self.assertTrue(all(i % 2 == 0 for i in attn_layers))

    def test_safetensors_autoshapes_hf_and_exl3(self):
        # tiny 2-layer Qwen3 hybrid model on disk: layer0 GDN, layer1 full-attention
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
                "model.language_model.layers.0.linear_attn.in_proj_z.weight": torch.zeros(
                    96 // 8, 8
                ),
                "model.language_model.layers.0.linear_attn.out_proj.weight": torch.zeros(8, 6),
                "model.language_model.layers.0.mlp.up_proj.weight": torch.zeros(12, 8),
                "model.language_model.layers.0.mlp.gate_proj.weight": torch.zeros(12, 8),
                "model.language_model.layers.0.mlp.down_proj.weight": torch.zeros(8, 12),
                "model.language_model.layers.1.self_attn.q_proj.weight": torch.zeros(2 * 6, 8),
                "model.language_model.layers.1.self_attn.k_proj.weight": torch.zeros(2, 8),
                "model.language_model.layers.1.self_attn.v_proj.weight": torch.zeros(2, 8),
                "model.language_model.layers.1.self_attn.o_proj.weight": torch.zeros(8, 6),
                "model.language_model.layers.1.mlp.up_proj.weight": torch.zeros(12, 8),
                "model.language_model.layers.1.mlp.gate_proj.weight": torch.zeros(12, 8),
                "model.language_model.layers.1.mlp.down_proj.weight": torch.zeros(8, 12),
                "model.language_model.layers.0.linear_attn.A_log": torch.zeros(2),
            }
            save_file(tensors, str(Path(td, "model.safetensors")))
            ad = get_adapter(td)
            self.assertIsInstance(ad, Qwen3HybridAdapter)
            spec = ad.load_model_spec(td)
            self.assertEqual(spec.n_layers, 2)
            self.assertEqual(spec.hidden_size, 8)
            self.assertEqual(len(spec.trunk()), 13)  # 6 GDN-layer + 7 attn-layer linears
            self.assertTrue(any(t.name.endswith("A_log") for t in spec.fp32_guards()))
            self.assertEqual(spec.head().params, 16 * 8)

    def test_safetensors_autoshapes_exl3(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = {
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "text_config": {
                    "model_type": "qwen3_5_text",
                    "num_hidden_layers": 1,
                    "hidden_size": 8,
                    "vocab_size": 16,
                },
            }
            Path(td, "config.json").write_text(json.dumps(cfg))
            base = "model.language_model.layers.0.mlp"
            tensors = {
                base + ".up_proj.suh": torch.zeros(8, dtype=torch.float16),
                base + ".up_proj.svh": torch.zeros(12, dtype=torch.float16),
                base + ".up_proj.trellis": torch.zeros(4, dtype=torch.uint16),
                base + ".gate_proj.suh": torch.zeros(8, dtype=torch.float16),
                base + ".gate_proj.svh": torch.zeros(12, dtype=torch.float16),
                base + ".gate_proj.trellis": torch.zeros(4, dtype=torch.uint16),
                base + ".down_proj.suh": torch.zeros(12, dtype=torch.float16),
                base + ".down_proj.svh": torch.zeros(8, dtype=torch.float16),
                base + ".down_proj.trellis": torch.zeros(4, dtype=torch.uint16),
                "lm_head.suh": torch.zeros(8, dtype=torch.float16),
                "lm_head.svh": torch.zeros(16, dtype=torch.float16),
                "lm_head.trellis": torch.zeros(4, dtype=torch.uint16),
                "model.language_model.embed_tokens.weight": torch.zeros(16, 8, dtype=torch.float16),
            }
            save_file(tensors, str(Path(td, "model.safetensors")))
            spec = Qwen3HybridAdapter().load_model_spec(td)
            self.assertEqual(len(spec.trunk()), 3)
            self.assertEqual(spec.head().params, 16 * 8)
            self.assertEqual(spec.embed().params, 16 * 8)

    def test_runtime_fp32_and_kv(self):
        cfg = self.ad.runtime_config()
        self.assertEqual(cfg["gdn_recurrent_dtype"], "fp32")
        self.assertEqual(cfg["attention_kv_quant_bits"], [4, 8])
        from hybrid_ptq.core import fp32_state

        kw = fp32_state.exllamav3_cache_kwargs()
        self.assertEqual(kw["recurrent_dtype"], torch.float)
        # exllamav3 is only installed on the GPU VM; inject a fake CacheLayer_quant locally
        # to verify the kwargs pass the class (not the invalid string "quant").
        import sys
        import types

        fake_exl3 = types.ModuleType("exllamav3")
        fake_cache = types.ModuleType("exllamav3.cache")

        class CacheLayer_quant:
            pass

        fake_cache.CacheLayer_quant = CacheLayer_quant
        fake_exl3.cache = fake_cache
        old_exl3, old_cache = sys.modules.get("exllamav3"), sys.modules.get("exllamav3.cache")
        sys.modules["exllamav3"] = fake_exl3
        sys.modules["exllamav3.cache"] = fake_cache
        try:
            kw8 = fp32_state.exllamav3_cache_kwargs(kv_bits=8)
        finally:
            if old_exl3 is None:
                sys.modules.pop("exllamav3", None)
            else:
                sys.modules["exllamav3"] = old_exl3
            if old_cache is None:
                sys.modules.pop("exllamav3.cache", None)
            else:
                sys.modules["exllamav3.cache"] = old_cache
        self.assertEqual(kw8["k_bits"], 8)
        self.assertIs(kw8["layer_type"], CacheLayer_quant)
        self.assertEqual(kw8["recurrent_dtype"], torch.float)
        with self.assertRaises(ValueError):
            fp32_state.exllamav3_cache_kwargs(kv_bits=3)


class TestQwen4MoeAdapter(unittest.TestCase):
    def setUp(self):
        self.ad = Qwen4MoeAdapter()

    def test_detect_and_normalize(self):
        cfg = {
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "text_config": {"model_type": "qwen4_moe_text"},
        }
        self.assertTrue(self.ad.detect(Path("."), cfg))
        self.assertEqual(
            self.ad.normalize_key("model.layers.3.mlp.gate"),
            "model.language_model.layers.3.mlp.gate",
        )
        self.assertEqual(
            self.ad.normalize_key("visual.blocks.0.attn.qkv"), "model.visual.blocks.0.attn.qkv"
        )

    def test_role_taxonomy_and_guards(self):
        cases = {
            "model.language_model.layers.0.linear_attn.in_proj_qkv": "ssm_in",
            "model.language_model.layers.0.linear_attn.in_proj_z": "ssm_gate",
            "model.language_model.layers.0.linear_attn.out_proj": "ssm_out",
            "model.language_model.layers.0.linear_attn.A_log": "fp32_guard",
            "model.language_model.layers.0.linear_attn.dt_bias": "fp32_guard",
            "model.language_model.layers.0.linear_attn.in_proj_a": "gdn_guard",
            "model.language_model.layers.0.linear_attn.conv1d": "gdn_guard",
            "model.language_model.layers.3.self_attn.q_proj": "attn_qo",
            "model.language_model.layers.3.self_attn.k_proj": "attn_kv",
            "model.language_model.layers.3.self_attn.v_proj": "attn_kv",
            "model.language_model.layers.3.self_attn.o_proj": "attn_qo",
            "model.language_model.layers.3.self_attn.indexer.index_qk_proj": "qsa_indexer",
            "model.language_model.layers.0.mlp.experts.17.gate_proj": "moe_expert",
            "model.language_model.layers.0.mlp.experts.17.up_proj": "moe_expert",
            "model.language_model.layers.0.mlp.experts.17.down_proj": "moe_expert",
            "model.language_model.layers.0.mlp.shared_expert.gate_proj": "moe_shared",
            "model.language_model.layers.0.mlp.shared_expert.up_proj": "moe_shared",
            "model.language_model.layers.0.mlp.shared_expert.down_proj": "moe_shared",
            "model.language_model.layers.0.mlp.gate": "moe_router",
            "model.language_model.layers.0.mlp.shared_expert_gate": "moe_router",
            "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down": "hyper_connection",
            "model.language_model.layers.0.mlp_hyper_connection.block_inject_weight": "hyper_connection",
            "model.language_model.hyper_connection_mixer.input_mix_weight_up": "hyper_connection",
            "model.language_model.layers.1.ple.key_proj": "ple_proj",
            "model.language_model.layers.1.ple.value_proj": "ple_proj",
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0": "ngram_sidecar",
            "lm_head": "vocab_out",
            "mtp.fc_hidden": "mtp",
            "model.visual.blocks.0.attn.qkv": "vision",
            "model.language_model.embed_tokens": "embed",
        }
        for k, role in cases.items():
            self.assertEqual(self.ad.role_of(k), role, k)
        self.assertTrue(self.ad.is_fp16_guard_key("model.language_model.layers.0.mlp.gate"))
        self.assertTrue(
            self.ad.is_fp16_guard_key(
                "model.language_model.layers.0.mlp_hyper_connection.block_inject_weight"
            )
        )

    def test_geometry_exact_qwen4_35b_counts(self):
        spec = build_qwen4_35b_spec()
        self.assertEqual(spec.n_layers, 40)
        self.assertEqual(spec.hidden_size, 2048)
        self.assertEqual(len(spec.trunk()), 30982)
        self.assertEqual(sum(t.params for t in spec.trunk()), 33_651_425_280)
        experts = [t for t in spec.trunk() if t.role == "moe_expert"]
        self.assertEqual(len(experts), 30_720)
        self.assertEqual(sum(1 for t in spec.trunk() if t.role == "moe_shared"), 120)
        self.assertEqual(sum(1 for t in spec.trunk() if t.role == "qsa_indexer"), 10)
        self.assertEqual(sum(1 for t in spec.trunk() if t.role == "ple_proj"), 2)
        self.assertEqual(spec.head().params, 508_559_360)
        self.assertEqual(spec.embed().params, 508_559_360)
        # PLE n-gram sidecar is tracked but strictly excluded from trunk/DP.
        sidecar = [t for t in spec.tensors if t.is_sidecar]
        self.assertEqual(len(sidecar), 131)
        self.assertEqual(sum(t.params for t in sidecar), 20_480_458_787)
        weights = [t for t in sidecar if t.name.endswith(("shard_0", "shard_127"))]
        self.assertEqual(len(weights), 2)
        self.assertEqual(
            sum(t.params for t in sidecar if ".ngram_embedding.shard_" in t.name), 20_480_458_752
        )
        self.assertFalse(any(t.name in {x.name for x in spec.trunk()} for t in sidecar))
        # MTP side-model quantization count: 768 experts + 3 shared + 5 attn + 2 fc = 778.
        self.assertEqual(len(spec.mtp()), 778)
        # Guards: routers/hyper-connections/norms FP16, A_log/dt_bias FP32.
        tr = {t.name: t for t in spec.tensors}
        self.assertTrue(tr["model.language_model.layers.0.mlp.gate"].fp16_guard)
        self.assertTrue(
            tr[
                "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down"
            ].fp16_guard
        )
        self.assertTrue(tr["model.language_model.layers.0.linear_attn.A_log"].fp32_guard)
        self.assertFalse(tr["model.language_model.layers.0.mlp.experts.0.gate_proj"].fp16_guard)

    def test_stacked_expert_expansion(self):
        out = self.ad.expand_stacked_weight(
            "model.language_model.layers.0.mlp.experts.gate_up_proj",
            (4, 1024, 2048),
        )
        self.assertEqual(len(out), 8)
        self.assertEqual(out["model.language_model.layers.0.mlp.experts.0.gate_proj"], (512, 2048))
        self.assertEqual(out["model.language_model.layers.0.mlp.experts.3.up_proj"], (512, 2048))
        down = self.ad.expand_stacked_weight(
            "model.language_model.layers.0.mlp.experts.down_proj",
            (4, 2048, 512),
        )
        self.assertEqual(len(down), 4)
        self.assertEqual(down["model.language_model.layers.0.mlp.experts.3.down_proj"], (2048, 512))

    def test_header_expansion_and_sidecar_exclusion(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = {
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "model_type": "qwen4_moe",
                "text_config": {
                    "model_type": "qwen4_moe_text",
                    "num_hidden_layers": 1,
                    "hidden_size": 8,
                    "vocab_size": 16,
                    "num_experts": 2,
                    "moe_intermediate_size": 4,
                    "shared_expert_intermediate_size": 4,
                    "layer_types": ["linear_attention"],
                    "ple_layer_ids": [1],
                    "ple_embed_dim": 8,
                    "ngram_size": 2,
                    "heads_per_ngram": 1,
                    "ngram_vocab_size_base": 100,
                    "split_ngram_parts": 1,
                    "make_ngram_vocab_size_divisible_by": 1,
                    "hc_count": 2,
                    "hc_lowrank": 4,
                    "linear_num_key_heads": 1,
                    "linear_num_value_heads": 1,
                    "linear_key_head_dim": 4,
                    "linear_value_head_dim": 4,
                    "num_attention_heads": 1,
                    "num_key_value_heads": 1,
                    "head_dim": 4,
                    "indexer_n_heads": 1,
                    "indexer_kv_heads": 1,
                    "indexer_head_dim": 4,
                },
            }
            Path(td, "config.json").write_text(json.dumps(cfg))
            tensors = {
                "model.language_model.embed_tokens.weight": torch.zeros(16, 8),
                "lm_head.weight": torch.zeros(16, 8),
                "model.language_model.layers.0.mlp.experts.gate_up_proj": torch.zeros(2, 8, 8),
                "model.language_model.layers.0.mlp.experts.down_proj": torch.zeros(2, 8, 4),
                "model.language_model.layers.0.mlp.gate.weight": torch.zeros(2, 8),
                "model.language_model.layers.0.mlp.shared_expert_gate.weight": torch.zeros(1, 8),
                "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight": torch.zeros(
                    4, 8
                ),
                "model.language_model.layers.0.mlp.shared_expert.up_proj.weight": torch.zeros(4, 8),
                "model.language_model.layers.0.mlp.shared_expert.down_proj.weight": torch.zeros(
                    8, 4
                ),
                "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight": torch.zeros(
                    2, 16
                ),
                "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": torch.zeros(12, 8),
                "model.language_model.layers.0.linear_attn.in_proj_z.weight": torch.zeros(4, 8),
                "model.language_model.layers.0.linear_attn.out_proj.weight": torch.zeros(8, 4),
                "model.language_model.layers.0.linear_attn.A_log": torch.zeros(1),
                "model.language_model.layers.0.ple.key_proj.weight": torch.zeros(16, 8),
                "model.language_model.layers.0.ple.value_proj.weight": torch.zeros(8, 8),
                "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight": torch.zeros(
                    101, 4
                ),
            }
            save_file(tensors, str(Path(td, "model.safetensors")))
            ad = get_adapter(td)
            self.assertIsInstance(ad, Qwen4MoeAdapter)
            spec = ad.load_model_spec(td)
            # 2 experts * 3 + 3 shared + 3 GDN + 2 PLE = 14 quantized trunk linears
            self.assertEqual(len(spec.trunk()), 14)
            self.assertEqual(sum(1 for t in spec.trunk() if t.role == "moe_expert"), 6)
            self.assertEqual(sum(1 for t in spec.trunk() if t.role == "ple_proj"), 2)
            sidecar = [t for t in spec.tensors if t.is_sidecar]
            self.assertEqual(len(sidecar), 1)
            self.assertTrue(sidecar[0].name.endswith("shard_0"))

    def test_runtime_config_locks(self):
        cfg = self.ad.runtime_config()
        self.assertEqual(cfg["gdn_recurrent_dtype"], "fp32")
        self.assertEqual(cfg["recurrent_dtype"], "torch.float")
        self.assertEqual(cfg["ngram_sidecar"]["bits"], 8)
        self.assertEqual(cfg["ngram_sidecar"]["resident_bytes"], 0)
        self.assertEqual(cfg["head_bits_min"], 6.0)
        self.assertEqual(cfg["mtp_bits"], 5.0)
        self.assertEqual(cfg["vision_bits"], 6.0)
        self.assertEqual(cfg["qsa_indexer_bits"], [6.0, 8.0])

    def test_bare_ngram_embedding_sidecar_and_export_group(self):
        from hybrid_ptq.core.export_stock import group_of

        bare = "model.language_model.layers.2.ple.ple_embedding.ngram_embedding"
        self.assertTrue(self.ad.is_sidecar_key(bare))
        self.assertTrue(self.ad.is_sidecar_key(bare + ".weight"))
        self.assertEqual(group_of(bare), "ngram_sidecar")
        self.assertEqual(group_of(bare + ".shard_0.trellis"), "ngram_sidecar")

    def test_qwen3_cache_kwargs_delegates_to_fp32_state(self):
        from hybrid_ptq.adapters.qwen3_hybrid import exllamav3_cache_kwargs as adapter_kwargs
        from hybrid_ptq.core.fp32_state import exllamav3_cache_kwargs as core_kwargs

        self.assertEqual(adapter_kwargs(kv_bits=None), core_kwargs(kv_bits=None))


if __name__ == "__main__":
    unittest.main()
