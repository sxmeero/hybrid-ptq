"""CPU unit tests for Batch 3: Qwen4 PLE helpers, header-only preflight, and calib_builder."""

from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from hybrid_ptq.adapters.qwen4_moe import Qwen4MoeAdapter
from hybrid_ptq.core import calib_builder, preflight


def _write_synthetic_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, list[int]]],
    metadata: dict[str, str] | None = None,
) -> None:
    """Write a minimal valid safetensors file using pure stdlib."""
    header: dict[str, object] = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    offset = 0
    for name, (dtype, shape) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset],
        }
    raw_header = json.dumps(header).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw_header)))
        f.write(raw_header)


def _make_qwen38_fixture(
    root: Path, *, extra_tensors: dict[str, tuple[str, list[int]]] | None = None
) -> None:
    cfg = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 256,
            "num_hidden_layers": 2,
            "vocab_size": 248320,
            "linear_key_head_dim": 128,
            "mtp_num_hidden_layers": 0,
            "mamba_ssm_dtype": "float32",
        },
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    tok_json = {
        "model": {"vocab": {f"tok_{i}": i for i in range(16)}},
        "added_tokens": [
            {"id": 248077, "content": "<|reserved_token_248077|>"},
            {"id": 248078, "content": "<|reserved_token_248078|>"},
        ],
    }
    (root / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
    (root / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "Qwen2TokenizerFast"}), encoding="utf-8"
    )
    tensors: dict[str, tuple[str, list[int]]] = {
        "model.embed_tokens.weight": ("BF16", [248320, 256]),
        "lm_head.weight": ("BF16", [248320, 256]),
        "model.layers.0.linear_attn.in_proj_qkv.weight": ("BF16", [512, 256]),
        "model.layers.0.linear_attn.in_proj_z.weight": ("BF16", [256, 256]),
        "model.layers.0.linear_attn.out_proj.weight": ("BF16", [256, 256]),
        "model.layers.0.linear_attn.in_proj_a.weight": ("BF16", [16, 256]),
        "model.layers.0.linear_attn.in_proj_b.weight": ("BF16", [16, 256]),
        "model.layers.0.linear_attn.A_log": ("F32", [16]),
        "model.layers.0.linear_attn.dt_bias": ("F32", [16]),
        "model.layers.0.mlp.gate_proj.weight": ("BF16", [512, 256]),
        "model.layers.0.mlp.up_proj.weight": ("BF16", [512, 256]),
        "model.layers.0.mlp.down_proj.weight": ("BF16", [256, 512]),
        "model.layers.1.self_attn.q_proj.weight": ("BF16", [512, 256]),
        "model.layers.1.self_attn.k_proj.weight": ("BF16", [128, 256]),
        "model.layers.1.self_attn.v_proj.weight": ("BF16", [128, 256]),
        "model.layers.1.self_attn.o_proj.weight": ("BF16", [256, 256]),
        "model.layers.1.input_layernorm.weight": ("BF16", [256]),
    }
    if extra_tensors:
        tensors.update(extra_tensors)
    _write_synthetic_safetensors(root / "model.safetensors", tensors, metadata={"format": "pt"})


def _make_qwen4_fixture(
    root: Path, *, extra_tensors: dict[str, tuple[str, list[int]]] | None = None
) -> None:
    cfg = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 256,
            "num_hidden_layers": 2,
            "vocab_size": 248320,
            "num_experts": 4,
            "ple_layer_ids": [2],
            "mtp_num_hidden_layers": 0,
        },
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    tok_json = {
        "model": {"vocab": {f"tok_{i}": i for i in range(16)}},
        "added_tokens": [{"id": 248077, "content": "<|reserved_token_248077|>"}],
    }
    (root / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
    (root / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "Qwen2TokenizerFast"}), encoding="utf-8"
    )
    tensors: dict[str, tuple[str, list[int]]] = {
        "model.language_model.embed_tokens.weight": ("BF16", [248320, 256]),
        "lm_head.weight": ("BF16", [248320, 256]),
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": ("BF16", [512, 256]),
        "model.language_model.layers.0.linear_attn.out_proj.weight": ("BF16", [256, 256]),
        "model.language_model.layers.0.mlp.experts.gate_up_proj": ("BF16", [4, 256, 256]),
        "model.language_model.layers.0.mlp.experts.down_proj": ("BF16", [4, 256, 128]),
        "model.language_model.layers.0.mlp.gate.weight": ("BF16", [4, 256]),
        "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight": ("BF16", [192, 256]),
        "model.language_model.layers.0.mlp.shared_expert.up_proj.weight": ("BF16", [192, 256]),
        "model.language_model.layers.0.mlp.shared_expert.down_proj.weight": ("BF16", [256, 192]),
        "model.language_model.layers.1.ple.key_proj.weight": ("BF16", [512, 256]),
        "model.language_model.layers.1.ple.value_proj.weight": ("BF16", [256, 256]),
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": (
            "U8",
            [64, 16],
        ),
        "model.language_model.layers.1.self_attn.q_proj.weight": ("BF16", [512, 256]),
        "model.language_model.layers.1.self_attn.k_proj.weight": ("BF16", [128, 256]),
        "model.language_model.layers.1.self_attn.v_proj.weight": ("BF16", [128, 256]),
        "model.language_model.layers.1.self_attn.o_proj.weight": ("BF16", [256, 256]),
        "model.language_model.layers.1.self_attn.indexer.index_qk_proj.weight": (
            "BF16",
            [256, 256],
        ),
    }
    if extra_tensors:
        tensors.update(extra_tensors)
    _write_synthetic_safetensors(root / "model.safetensors", tensors, metadata={"format": "pt"})


class TestQwen4PleHelpers(unittest.TestCase):
    def test_ple_layer_idx_and_prefix(self):
        adapter = Qwen4MoeAdapter()
        # Default [2] -> 0-indexed 1
        self.assertEqual(adapter.ple_layer_idx(None), 1)
        self.assertEqual(adapter.ple_layer_idx({}), 1)
        self.assertEqual(
            adapter.ple_ngram_prefix(),
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding",
        )
        # Nested text_config
        self.assertEqual(adapter.ple_layer_idx({"text_config": {"ple_layer_ids": [2]}}), 1)
        # Nested llm_config with custom 1-indexed id
        self.assertEqual(adapter.ple_layer_idx({"llm_config": {"ple_layer_ids": [5]}}), 4)
        self.assertEqual(
            adapter.ple_ngram_prefix({"llm_config": {"ple_layer_ids": [5]}}),
            "model.language_model.layers.4.ple.ple_embedding.ngram_embedding",
        )
        # Multiple layer IDs
        self.assertEqual(adapter.ple_layer_indices({"ple_layer_ids": [2, 6]}), [1, 5])

    def test_ple_layer_idx_invalid_raises(self):
        adapter = Qwen4MoeAdapter()
        for bad_cfg in (
            {"ple_layer_ids": []},
            {"ple_layer_ids": [0]},
            {"ple_layer_ids": [-1]},
            {"text_config": {"ple_layer_ids": [0]}},
            {"ple_layer_ids": [True]},
            {"ple_layer_ids": [2.5]},
            {"ple_layer_ids": ["bad"]},
        ):
            with self.assertRaises(ValueError, msg=f"expected ValueError for {bad_cfg!r}"):
                adapter.ple_layer_idx(bad_cfg)


class TestPreflightSafetensorsStdlib(unittest.TestCase):
    def test_valid_indexed_shards(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_synthetic_safetensors(
                root / "model-00001-of-00002.safetensors",
                {"a.weight": ("BF16", [16, 16])},
                metadata={"format": "pt"},
            )
            _write_synthetic_safetensors(
                root / "model-00002-of-00002.safetensors",
                {"b.weight": ("F32", [32])},
            )
            idx = {
                "weight_map": {
                    "a.weight": "model-00001-of-00002.safetensors",
                    "b.weight": "model-00002-of-00002.safetensors",
                }
            }
            (root / "model.safetensors.index.json").write_text(json.dumps(idx), encoding="utf-8")
            tensors, meta = preflight.read_safetensors_headers_stdlib(root)
            self.assertEqual(tensors["a.weight"]["shape"], (16, 16))
            self.assertEqual(tensors["a.weight"]["dtype"], "BF16")
            self.assertEqual(tensors["b.weight"]["shape"], (32,))
            self.assertEqual(meta["model-00001-of-00002.safetensors"], {"format": "pt"})

    def test_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "model"
            root.mkdir()
            idx = {"weight_map": {"a.weight": "../escape.safetensors"}}
            (root / "model.safetensors.index.json").write_text(json.dumps(idx), encoding="utf-8")
            with self.assertRaises(ValueError):
                preflight.read_safetensors_headers_stdlib(root)

    def test_allows_hf_cache_symlinked_shard_file(self):
        with tempfile.TemporaryDirectory() as td:
            blobs = Path(td) / "blobs"
            snap = Path(td) / "snapshots" / "rev1"
            blobs.mkdir(parents=True)
            snap.mkdir(parents=True)
            target = blobs / "abc123.safetensors"
            _write_synthetic_safetensors(target, {"a.weight": ("BF16", [16, 16])})
            link = snap / "model-00001-of-00001.safetensors"
            try:
                link.symlink_to(target)
            except OSError:
                self.skipTest("symlink creation not permitted in this environment")
            idx = {"weight_map": {"a.weight": "model-00001-of-00001.safetensors"}}
            (snap / "model.safetensors.index.json").write_text(json.dumps(idx), encoding="utf-8")
            tensors, _meta = preflight.read_safetensors_headers_stdlib(snap)
            self.assertEqual(tensors["a.weight"]["shape"], (16, 16))

    def test_rejects_conflicting_duplicates(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_synthetic_safetensors(root / "s1.safetensors", {"x.weight": ("BF16", [16, 16])})
            _write_synthetic_safetensors(root / "s2.safetensors", {"x.weight": ("BF16", [32, 16])})
            with self.assertRaises(ValueError):
                preflight.read_safetensors_headers_stdlib(root)

    def test_rejects_corrupt_header_lengths(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Header length 0
            (root / "zero.safetensors").write_bytes(struct.pack("<Q", 0))
            with self.assertRaises(ValueError):
                preflight.read_safetensors_headers_stdlib(root)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Absurd header length > 256 MB
            (root / "huge.safetensors").write_bytes(
                struct.pack("<Q", preflight.MAX_SAFETENSORS_HEADER_BYTES + 1)
            )
            with self.assertRaises(ValueError):
                preflight.read_safetensors_headers_stdlib(root)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Header length exceeds file size
            (root / "trunc.safetensors").write_bytes(struct.pack("<Q", 1024) + b"{}")
            with self.assertRaises(ValueError):
                preflight.read_safetensors_headers_stdlib(root)


class TestPreflightInspectHfDir(unittest.TestCase):
    def test_qwen38_and_qwen4_pass_all_9_checks(self):
        for label, builder in (("qwen38", _make_qwen38_fixture), ("qwen4", _make_qwen4_fixture)):
            with (
                tempfile.TemporaryDirectory() as td,
                mock.patch(
                    "hybrid_ptq.core.preflight._detect_exllamav3_version", return_value=None
                ),
            ):
                root = Path(td)
                builder(root)
                report = preflight.inspect_hf_dir(root)
                self.assertEqual(len(report["checks"]), 9, label)
                self.assertTrue(
                    report["pass"], f"{label} failed: {report['checks']} {report['details']}"
                )
                self.assertTrue(all(report["checks"].values()))
                # V_tok vs V_pad padded tail detected
                vt = report["details"]["vocab_padded_tail"]
                self.assertEqual(vt["v_tok"], 248077)
                self.assertEqual(vt["v_pad"], 248320)
                self.assertEqual(vt["padded_tail_count"], 243)
                self.assertTrue(vt["has_padded_tail"])
                # Linux + Windows WDDM peak VRAM reported
                vram = report["details"]["peak_vram_dry_run"]
                self.assertGreater(vram["windows_wddm_gib"], vram["linux_gib"])
                if label == "qwen4":
                    self.assertEqual(report["details"]["config_nesting"]["ple_layer_idx"], 1)
                    self.assertEqual(report["details"]["linear_alignment"]["non_128_count"], 3)

    def test_misaligned_16_fails_linear_alignment(self):
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch("hybrid_ptq.core.preflight._detect_exllamav3_version", return_value=None),
        ):
            root = Path(td)
            _make_qwen38_fixture(
                root,
                extra_tensors={"model.layers.0.mlp.gate_proj.weight": ("BF16", [510, 256])},
            )
            report = preflight.inspect_hf_dir(root)
            self.assertFalse(report["checks"]["linear_alignment"])
            self.assertFalse(report["pass"])
            self.assertEqual(report["pass"], all(report["checks"].values()))

    def test_odd_stacked_expert_fails_divisibility(self):
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch("hybrid_ptq.core.preflight._detect_exllamav3_version", return_value=None),
        ):
            root = Path(td)
            _make_qwen4_fixture(
                root,
                extra_tensors={
                    "model.language_model.layers.0.mlp.experts.gate_up_proj": (
                        "BF16",
                        [4, 255, 256],
                    )
                },
            )
            report = preflight.inspect_hf_dir(root)
            self.assertFalse(report["checks"]["stacked_expert_divisibility"])
            self.assertFalse(report["pass"])

    def test_unknown_role_fails_loudly(self):
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch("hybrid_ptq.core.preflight._detect_exllamav3_version", return_value=None),
        ):
            root = Path(td)
            _make_qwen38_fixture(
                root,
                extra_tensors={"model.layers.0.mystery_proj.weight": ("BF16", [256, 256])},
            )
            report = preflight.inspect_hf_dir(root)
            self.assertFalse(report["checks"]["no_unknown_quantizable_roles"])
            self.assertIn(
                "model.language_model.layers.0.mystery_proj",
                report["details"]["no_unknown_quantizable_roles"]["unknown_role_keys"],
            )
            self.assertFalse(report["pass"])

    def test_missing_auto_map_module_fails_trust_remote_code_probe(self):
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch("hybrid_ptq.core.preflight._detect_exllamav3_version", return_value=None),
        ):
            root = Path(td)
            _make_qwen38_fixture(root)
            cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
            cfg["auto_map"] = {"AutoModelForCausalLM": "modeling_custom.CustomModel"}
            (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            report = preflight.inspect_hf_dir(root)
            self.assertFalse(report["checks"]["trust_remote_code_probe"])
            self.assertTrue(
                report["details"]["trust_remote_code_probe"]["requires_trust_remote_code"]
            )
            self.assertIn(
                "modeling_custom.py",
                report["details"]["trust_remote_code_probe"]["missing_local_files"],
            )
            self.assertFalse(report["pass"])

    def test_vision_stem_coverage_539_parity(self):
        def _vision_dict(count: int) -> dict[str, tuple[str, list[int]]]:
            return {
                f"vision_model.blocks.{i}.proj.weight": ("BF16", [16, 16]) for i in range(count)
            }

        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch("hybrid_ptq.core.preflight._detect_exllamav3_version", return_value=None),
        ):
            root = Path(td)
            _make_qwen38_fixture(root, extra_tensors=_vision_dict(393))
            cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
            cfg["vision_final_layernorm"] = False
            (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            report = preflight.inspect_hf_dir(root)
            self.assertFalse(report["checks"]["vision_stem_coverage"])
            self.assertEqual(report["details"]["vision_stem_coverage"]["expected_vision_keys"], 394)
            self.assertEqual(report["details"]["vision_stem_coverage"]["logical_stem_count"], 393)
            self.assertFalse(report["pass"])

        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch("hybrid_ptq.core.preflight._detect_exllamav3_version", return_value=None),
        ):
            root = Path(td)
            _make_qwen38_fixture(root, extra_tensors=_vision_dict(394))
            cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
            cfg["vision_final_layernorm"] = False
            (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            report = preflight.inspect_hf_dir(root)
            self.assertTrue(report["checks"]["vision_stem_coverage"])
            self.assertTrue(report["pass"])

    def test_exllamav3_security_floor(self):
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch("hybrid_ptq.core.preflight._detect_exllamav3_version", return_value="1.7.5"),
        ):
            root = Path(td)
            _make_qwen38_fixture(root)
            report = preflight.inspect_hf_dir(root)
            self.assertFalse(report["checks"]["exllamav3_security_floor"])
            self.assertFalse(report["pass"])

        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch("hybrid_ptq.core.preflight._detect_exllamav3_version", return_value="1.7.6"),
        ):
            root = Path(td)
            _make_qwen38_fixture(root)
            report = preflight.inspect_hf_dir(root)
            self.assertTrue(report["checks"]["exllamav3_security_floor"])
            self.assertTrue(report["details"]["exllamav3_security_floor"]["below_recommended"])
            self.assertTrue(report["pass"])

        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch("hybrid_ptq.core.preflight._detect_exllamav3_version", return_value=None),
        ):
            root = Path(td)
            _make_qwen38_fixture(root)
            report = preflight.inspect_hf_dir(root, require_exl3=True)
            self.assertFalse(report["checks"]["exllamav3_security_floor"])
            self.assertFalse(report["pass"])

    def test_cli_help_without_torch_or_safetensors(self):
        code = (
            "import sys\n"
            "from hybrid_ptq.core import preflight\n"
            "try:\n"
            "  preflight.main(['--help'])\n"
            "except SystemExit as e:\n"
            "  assert e.code == 0, e.code\n"
            "assert 'torch' not in sys.modules, 'torch was imported!'\n"
            "assert 'safetensors' not in sys.modules, 'safetensors was imported!'\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)


class TestCalibBuilder(unittest.TestCase):
    def _synthetic_docs(
        self, n_short: int = 120, n_long: int = 50, long_len: int = 2100
    ) -> list[dict[str, object]]:
        docs: list[dict[str, object]] = []
        domains = ("wikitext", "gsm8k", "code")
        for i in range(n_short):
            docs.append(
                {
                    "text": f"short document number {i}   with whitespace",
                    "input_ids": [i % 100 + 1] * 128,
                    "domain": domains[i % len(domains)],
                }
            )
        for i in range(n_long):
            docs.append(
                {
                    "text": f"long document number {i}   spanning sparse attention",
                    "input_ids": [i % 100 + 10] * long_len,
                    "domain": domains[i % len(domains)],
                }
            )
        return docs

    def test_deterministic_and_seed_sensitive(self):
        docs = self._synthetic_docs()
        s1 = calib_builder.assign_disjoint_splits(
            docs, n_train=64, n_selection=20, n_lockbox=20, seed=42
        )
        s2 = calib_builder.assign_disjoint_splits(
            docs, n_train=64, n_selection=20, n_lockbox=20, seed=42
        )
        s3 = calib_builder.assign_disjoint_splits(
            docs, n_train=64, n_selection=20, n_lockbox=20, seed=99
        )
        for name in ("train", "selection", "lockbox"):
            self.assertEqual(
                [d["sha256"] for d in s1[name]],
                [d["sha256"] for d in s2[name]],
            )
        self.assertNotEqual(
            [d["sha256"] for d in s1["lockbox"]],
            [d["sha256"] for d in s3["lockbox"]],
        )

    def test_dedup_prevents_cross_split_leakage(self):
        docs = self._synthetic_docs(n_short=90, n_long=40)
        # Inject normalized duplicates across domains.
        for i in range(25):
            dup = dict(docs[i])
            dup["text"] = f"  {str(dup['text']).upper()}\r\n  "
            dup["domain"] = "duplicate_source"
            docs.append(dup)
        splits = calib_builder.assign_disjoint_splits(
            docs, n_train=40, n_selection=20, n_lockbox=20, seed=7
        )
        sets = {k: {d["sha256"] for d in v} for k, v in splits.items()}
        self.assertFalse(sets["train"] & sets["selection"])
        self.assertFalse(sets["train"] & sets["lockbox"])
        self.assertFalse(sets["selection"] & sets["lockbox"])

    def test_enforces_min_long_fraction(self):
        # Not enough >2051-token sequences for 25% of 100 total docs (need >= 25).
        docs = self._synthetic_docs(n_short=90, n_long=10, long_len=2100)
        with self.assertRaises(ValueError):
            calib_builder.assign_disjoint_splits(
                docs,
                n_train=60,
                n_selection=20,
                n_lockbox=20,
                seed=1234,
                min_long_fraction=0.25,
                long_token_threshold=2051,
            )

    def test_build_calib_splits_json_and_pt_with_cal_data(self):
        docs = self._synthetic_docs(n_short=120, n_long=50, long_len=2100)
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "json_run"
            manifest_j = calib_builder.build_calib_splits(
                out_json,
                docs=docs,
                n_train=88,
                n_selection=16,
                n_lockbox=16,
                seed=1234,
                output_format="json",
                write_cal_data=False,
            )
            self.assertTrue(manifest_j["zero_overlap_verified"])
            self.assertTrue((out_json / "manifest.json").is_file())
            for fname, info in manifest_j["files"].items():
                actual = hashlib.sha256((out_json / fname).read_bytes()).hexdigest()
                self.assertEqual(actual, info["sha256"])

            out_pt = Path(td) / "pt_run"
            manifest_pt = calib_builder.build_calib_splits(
                out_pt,
                docs=docs,
                n_train=88,
                n_selection=16,
                n_lockbox=16,
                seed=1234,
                output_format="pt",
                write_cal_data=True,
                cal_min_2k_rows=64,
            )
            self.assertTrue((out_pt / "train.pt").is_file())
            self.assertTrue((out_pt / "selection.pt").is_file())
            self.assertTrue((out_pt / "lockbox.pt").is_file())
            self.assertTrue((out_pt / "cal_data.safetensors").is_file())
            self.assertIsNotNone(manifest_pt["cal_data"])
            self.assertEqual(manifest_pt["cal_data"]["n_2k"], 66)
            self.assertEqual(manifest_pt["cal_data"]["n_4k"], 22)
            for fname, info in manifest_pt["files"].items():
                actual = hashlib.sha256((out_pt / fname).read_bytes()).hexdigest()
                self.assertEqual(actual, info["sha256"])


if __name__ == "__main__":
    unittest.main()
