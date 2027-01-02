"""CPU tests for v1.1.0 unified CLI routing, verify_docs, release_manifest, and packaging."""

from __future__ import annotations

import json
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import hybrid_ptq.core as core_pkg
from hybrid_ptq import cli
from hybrid_ptq.core import verify_docs

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestUnifiedCli(unittest.TestCase):
    def test_commands_contains_all_ten_subcommands(self):
        expected = {
            "compile",
            "calibrate",
            "convert",
            "recover",
            "export",
            "eval",
            "inspect-hf",
            "build-calib",
            "verify-docs",
            "qa",
        }
        self.assertEqual(set(cli.COMMANDS.keys()), expected)
        for cmd in expected:
            self.assertIn(cmd, cli.HELP)

    def test_convert_routing_qwen4_and_default(self):
        seen: dict[str, list[str]] = {}
        fake_q4 = types.ModuleType("hybrid_ptq.core.qwen4_pipeline")
        fake_q4.main = lambda argv: seen.update(q4=list(argv)) or 0
        fake_std = types.ModuleType("hybrid_ptq.core.convert_exl3")
        fake_std.main = lambda argv: seen.update(std=list(argv)) or 0

        with (
            mock.patch.dict(
                sys.modules,
                {
                    "hybrid_ptq.core.qwen4_pipeline": fake_q4,
                    "hybrid_ptq.core.convert_exl3": fake_std,
                },
            ),
            mock.patch.object(core_pkg, "qwen4_pipeline", fake_q4, create=True),
            mock.patch.object(core_pkg, "convert_exl3", fake_std, create=True),
        ):
            rc1 = cli.main(["convert", "--family", "qwen4_moe", "convert", "--bits", "2.5"])
            self.assertEqual(rc1, 0)
            self.assertEqual(seen["q4"], ["convert", "--bits", "2.5"])

            rc2 = cli.main(["convert", "--family=qwen4_moe", "prepare-ngram", "--hf-dir", "h"])
            self.assertEqual(rc2, 0)
            self.assertEqual(seen["q4"], ["prepare-ngram", "--hf-dir", "h"])

            rc3 = cli.main(["convert", "--check-api"])
            self.assertEqual(rc3, 0)
            self.assertEqual(seen["std"], ["--check-api"])

            rc4 = cli.main(["convert", "--family", "unknown_arch"])
            self.assertEqual(rc4, 2)

            rc5 = cli.main(["convert", "--family"])
            self.assertEqual(rc5, 2)

    def test_recover_routing_qwen4_stages_and_default(self):
        seen: dict[str, list[str]] = {}
        fake_onq = types.ModuleType("hybrid_ptq.core.qwen4_onq")
        fake_onq.main = lambda argv: seen.update(onq=list(argv)) or 0
        fake_ref = types.ModuleType("hybrid_ptq.core.qwen4_reference")
        fake_ref.main = lambda argv: seen.update(ref=list(argv)) or 0
        fake_tgt = types.ModuleType("hybrid_ptq.core.qwen4_targets")
        fake_tgt.main = lambda argv: seen.update(tgt=list(argv)) or 0
        fake_std = types.ModuleType("hybrid_ptq.core.onq_trainer")
        fake_std.main = lambda argv: seen.update(std=list(argv)) or 0

        with (
            mock.patch.dict(
                sys.modules,
                {
                    "hybrid_ptq.core.qwen4_onq": fake_onq,
                    "hybrid_ptq.core.qwen4_reference": fake_ref,
                    "hybrid_ptq.core.qwen4_targets": fake_tgt,
                    "hybrid_ptq.core.onq_trainer": fake_std,
                },
            ),
            mock.patch.object(core_pkg, "qwen4_onq", fake_onq, create=True),
            mock.patch.object(core_pkg, "qwen4_reference", fake_ref, create=True),
            mock.patch.object(core_pkg, "qwen4_targets", fake_tgt, create=True),
            mock.patch.object(core_pkg, "onq_trainer", fake_std, create=True),
        ):
            rc1 = cli.main(["recover", "--family", "qwen4_moe", "--steps", "80"])
            self.assertEqual(rc1, 0)
            self.assertEqual(seen["onq"], ["--steps", "80"])

            rc2 = cli.main(
                ["recover", "--family=qwen4_moe", "--stage", "reference", "build-golden"]
            )
            self.assertEqual(rc2, 0)
            self.assertEqual(seen["ref"], ["build-golden"])

            rc3 = cli.main(["recover", "--family", "qwen4_moe", "--stage=targets", "build-targets"])
            self.assertEqual(rc3, 0)
            self.assertEqual(seen["tgt"], ["build-targets"])

            rc4 = cli.main(["recover", "--steps", "40"])
            self.assertEqual(rc4, 0)
            self.assertEqual(seen["std"], ["--steps", "40"])

            rc5 = cli.main(["recover", "--family", "qwen4_moe", "--stage", "bogus"])
            self.assertEqual(rc5, 2)


class TestVerifyDocs(unittest.TestCase):
    def _build_minimal_valid_repo(self, root: Path) -> None:
        (root / "hybrid_ptq").mkdir(parents=True, exist_ok=True)
        (root / "docs").mkdir(parents=True, exist_ok=True)
        (root / "results").mkdir(parents=True, exist_ok=True)
        (root / "hybrid_ptq" / "__init__.py").write_text(
            '__version__ = "1.0.3"\n', encoding="utf-8"
        )
        (root / "pyproject.toml").write_text(
            '[project]\nname = "hybrid-ptq"\nversion = "1.0.3"\n', encoding="utf-8"
        )
        (root / "CITATION.cff").write_text('version: "1.0.3"\n', encoding="utf-8")
        (root / "SECURITY.md").write_text("exllamav3 >= 1.7.6\n", encoding="utf-8")
        (root / "README.md").write_text(
            "exllamav3 >= 1.7.6\n"
            "metric 0.06987\n"
            "```python\n"
            "cache = Cache(model, recurrent_dtype=torch.float32)\n"
            "model.load(progressbar=True)\n"
            "```\n"
            "version = {1.0.3}\n",
            encoding="utf-8",
        )
        (root / "docs" / "RUNNING_CHECKPOINTS.md").write_text(
            "exllamav3 >= 1.7.6\n"
            "```python\n"
            "cache = Cache(model, recurrent_dtype=torch.float32)\n"
            "model.load(progressbar=True)\n"
            "```\n",
            encoding="utf-8",
        )
        manifest = {
            "schema_version": 1,
            "version": "1.0.3",
            "exllamav3_security_floor": "1.7.6",
            "recurrent_dtype": "torch.float",
            "doc_sync_rules": {
                "security_floor_files": ["README.md", "SECURITY.md", "docs/RUNNING_CHECKPOINTS.md"],
                "recurrent_dtype_files": ["README.md", "docs/RUNNING_CHECKPOINTS.md"],
                "required_doc_tokens": {"README.md": ["0.06987"]},
            },
        }
        (root / "results" / "release_manifest.json").write_text(
            json.dumps(manifest), encoding="utf-8"
        )

    def test_live_repo_passes_verify_docs(self):
        report = verify_docs.verify_docs(REPO_ROOT)
        self.assertTrue(report["pass"], json.dumps(report, indent=2))
        self.assertTrue(all(report["checks"].values()))
        self.assertGreaterEqual(report["details"]["python_code_blocks"]["blocks_checked"], 2)

    def test_catches_syntax_error(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._build_minimal_valid_repo(root)
            readme = root / "README.md"
            readme.write_text(
                readme.read_text(encoding="utf-8") + "\n```python\ndef broken(:\n    pass\n```\n",
                encoding="utf-8",
            )
            report = verify_docs.verify_docs(root)
            self.assertFalse(report["pass"])
            self.assertFalse(report["checks"]["python_code_blocks"])
            self.assertEqual(len(report["details"]["python_code_blocks"]["syntax_errors"]), 1)

    def test_catches_unsafe_weights_only_false(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._build_minimal_valid_repo(root)
            readme = root / "README.md"
            bad_kw = "weights_only" + "=False"
            readme.write_text(
                readme.read_text(encoding="utf-8")
                + f'\n```python\nobj = torch.load("x.pt", {bad_kw})\n```\n',
                encoding="utf-8",
            )
            report = verify_docs.verify_docs(root)
            self.assertFalse(report["pass"])
            rules = [u["rule"] for u in report["details"]["python_code_blocks"]["unsafe_patterns"]]
            self.assertIn("no_weights_only_false", rules)

    def test_catches_model_load_before_cache(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._build_minimal_valid_repo(root)
            readme = root / "README.md"
            readme.write_text(
                readme.read_text(encoding="utf-8")
                + "\n```python\nmodel.load(progressbar=True)\ncache = Cache(model)\n```\n",
                encoding="utf-8",
            )
            report = verify_docs.verify_docs(root)
            self.assertFalse(report["pass"])
            rules = [u["rule"] for u in report["details"]["python_code_blocks"]["unsafe_patterns"]]
            self.assertIn("cache_before_model_load", rules)

    def test_catches_version_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._build_minimal_valid_repo(root)
            (root / "pyproject.toml").write_text(
                '[project]\nname = "hybrid-ptq"\nversion = "9.9.9"\n', encoding="utf-8"
            )
            report = verify_docs.verify_docs(root)
            self.assertFalse(report["pass"])
            self.assertFalse(report["checks"]["version_sync"])
            self.assertIn("pyproject.toml", report["details"]["version_sync"]["mismatches"])

    def test_catches_missing_security_floor_and_missing_metric(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._build_minimal_valid_repo(root)
            (root / "README.md").write_text(
                "exllamav3 >= 1.6.0\n"
                "```python\n"
                "cache = Cache(model, recurrent_dtype=torch.float32)\n"
                "model.load(progressbar=True)\n"
                "```\n"
                "version = {1.0.3}\n",
                encoding="utf-8",
            )
            report = verify_docs.verify_docs(root)
            self.assertFalse(report["pass"])
            self.assertFalse(report["checks"]["manifest_doc_sync"])
            ds = report["details"]["manifest_doc_sync"]
            self.assertIn("README.md", ds["missing_floor"])
            self.assertTrue(ds["stale_lower_floors"])
            self.assertIn({"file": "README.md", "token": "0.06987"}, ds["missing_tokens"])


class TestPyprojectGpuExtras(unittest.TestCase):
    def test_gpu_extras_include_tiktoken_and_huggingface_hub(self):
        txt = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        try:
            import tomllib  # type: ignore[import-not-found]
        except ModuleNotFoundError:
            m_ver = re.search(r'^version\s*=\s*"([^"]+)"', txt, re.M)
            self.assertIsNotNone(m_ver)
            self.assertEqual(m_ver.group(1), "1.0.3")
            m_gpu = re.search(r"^gpu\s*=\s*\[(.*?)\]", txt, re.M | re.S)
            self.assertIsNotNone(m_gpu)
            gpu_deps = re.findall(r'"([^"]+)"', m_gpu.group(1))
        else:
            data = tomllib.loads(txt)
            self.assertEqual(data["project"]["version"], "1.0.3")
            gpu_deps = data["project"]["optional-dependencies"]["gpu"]
        self.assertTrue(any(d.startswith("tiktoken") for d in gpu_deps), gpu_deps)
        self.assertTrue(any(d.startswith("huggingface_hub") for d in gpu_deps), gpu_deps)


if __name__ == "__main__":
    unittest.main()
