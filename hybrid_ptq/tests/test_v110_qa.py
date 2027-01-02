"""CPU unit tests for hybrid_ptq.qa runtime verification primitives and profiler."""

from __future__ import annotations

import ast
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from hybrid_ptq.qa import (
    FourStageProfiler,
    HookReturnNoneGuard,
    check_hook_return_none_contract,
    check_width_and_chunk_lock,
    compute_finite_logit_diff,
    evaluate_disk_vs_ram_parity,
    evaluate_kv_drift_separation,
    evaluate_sustained_mtp_turns,
    query_nvidia_smi,
    read_proc_mem_mib,
    runner,
    summarize_qa_result,
    verify_valid_vocab_masking,
)

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None
    nn = None

QA_DIR = Path(__file__).resolve().parents[1] / "qa"


class TestSummarizeQAResult(unittest.TestCase):
    def test_strict_all_pass_and_single_false_flips_pass(self):
        ok = summarize_qa_result({"a": True, "b": True}, {"x": 1}, meta={"suite": "smoke"})
        self.assertTrue(ok["pass"])
        self.assertEqual(ok["failed_checks"], [])
        self.assertEqual(ok["meta"]["suite"], "smoke")

        bad = summarize_qa_result({"a": True, "b": False, "c": True})
        self.assertFalse(bad["pass"])
        self.assertEqual(bad["failed_checks"], ["b"])

    def test_empty_or_non_bool_raises_value_error(self):
        with self.assertRaises(ValueError):
            summarize_qa_result({})
        with self.assertRaises(ValueError):
            summarize_qa_result({"a": 1})  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            summarize_qa_result({"a": None})  # type: ignore[dict-item]


@unittest.skipIf(torch is None, "torch not installed")
class TestLogitAndMaskChecks(unittest.TestCase):
    def test_compute_finite_logit_diff_catches_nan_inf_and_padded_leak(self):
        a = torch.tensor([[2.0, 1.0, 0.5, 0.1, 20.0, 19.0]])
        b = torch.tensor([[2.0, 1.0, 0.5, 0.1, 21.0, 18.0]])
        rep = compute_finite_logit_diff(a, b, valid_vocab=4)
        self.assertTrue(rep["all_finite"])
        self.assertEqual(rep["max_abs_diff"], 0.0)
        self.assertEqual(rep["kl_a_to_b"], 0.0)
        self.assertEqual(rep["padded_tail_tokens"], 2)
        self.assertTrue(rep["padded_tail_argmax_leaks"])
        self.assertAlmostEqual(rep["padded_tail_max_abs_diff"], 1.0, places=5)

        nan_a = a.clone()
        nan_a[0, 1] = float("nan")
        rep_nan = compute_finite_logit_diff(nan_a, b, valid_vocab=4)
        self.assertFalse(rep_nan["all_finite"])
        self.assertEqual(rep_nan["non_finite_a"], 1)
        self.assertIsNone(rep_nan["max_abs_diff"])

        inf_b = b.clone()
        inf_b[0, 0] = float("inf")
        rep_inf = compute_finite_logit_diff(a, inf_b, valid_vocab=4)
        self.assertFalse(rep_inf["all_finite"])
        self.assertEqual(rep_inf["non_finite_b"], 1)

    def test_verify_valid_vocab_masking(self):
        logits = torch.tensor([[1.0, 3.0, 0.5, 50.0, 60.0]])
        rep = verify_valid_vocab_masking(logits, valid_vocab=3)
        self.assertTrue(rep["passed"])
        self.assertTrue(rep["masked_tail_all_neginf"])
        self.assertEqual(rep["padded_tail_prob"], 0.0)
        self.assertTrue(rep["argmax_in_valid"])
        self.assertTrue(rep["raw_argmax_leaks"])

        bad_logits = logits.clone()
        bad_logits[0, 1] = float("nan")
        bad_rep = verify_valid_vocab_masking(bad_logits, valid_vocab=3)
        self.assertFalse(bad_rep["passed"])


@unittest.skipIf(torch is None or nn is None, "torch not installed")
class TestHookReturnNoneContract(unittest.TestCase):
    def test_runtime_guard_passes_none_and_fails_tensor_return(self):
        mod_ok = nn.Linear(4, 4)
        seen = []

        def good_hook(_m, _inp, out):
            seen.append(tuple(out.shape))
            return None

        mod_ok.register_forward_hook(good_hook)
        x = torch.randn(2, 4)
        with HookReturnNoneGuard(mod_ok) as guard:
            mod_ok(x)
        rep_ok = guard.report()
        self.assertTrue(rep_ok["passed"])
        self.assertEqual(rep_ok["hooks_inspected"], 1)
        self.assertEqual(rep_ok["hooks_invoked"], 1)
        self.assertEqual(len(seen), 1)

        mod_bad = nn.Linear(4, 4)

        def bad_hook(_m, _inp, out):
            return out * 2.0

        mod_bad.register_forward_hook(bad_hook)
        rep_bad = check_hook_return_none_contract(mod_bad, sample_run=lambda: mod_bad(x))
        self.assertFalse(rep_bad["passed"])
        self.assertEqual(len(rep_bad["violations"]), 1)
        self.assertIn("bad_hook", rep_bad["violations"][0]["hook_name"])
        self.assertEqual(rep_bad["violations"][0]["return_type"], "Tensor")

    def test_static_audit_detects_non_none_return(self):
        mod = nn.Linear(4, 4)

        def good_hook(_m, _inp, _out):
            return None

        def bad_lambda_holder():
            return lambda _m, _inp, out: out

        mod.register_forward_hook(good_hook)
        self.assertTrue(check_hook_return_none_contract(mod)["passed"])

        mod.register_forward_hook(bad_lambda_holder())
        rep = check_hook_return_none_contract(mod)
        self.assertFalse(rep["passed"])
        self.assertEqual(len(rep["violations"]), 1)


class TestWidthChunkLock(unittest.TestCase):
    def test_matching_passes_and_mismatch_fails(self):
        base = {
            "seq_len": 128,
            "chunk_size": 128,
            "valid_vocab": 248077,
            "recurrent_dtype": "torch.float32",
        }
        alias = {**base, "recurrent_dtype": "fp32"}
        self.assertTrue(check_width_and_chunk_lock(base, alias)["passed"])

        bad_chunk = {**base, "chunk_size": 64}
        rep_c = check_width_and_chunk_lock(base, bad_chunk)
        self.assertFalse(rep_c["passed"])
        self.assertIn("chunk_size", rep_c["mismatches"])

        bad_seq = {**base, "seq_len": 256}
        rep_s = check_width_and_chunk_lock(base, bad_seq)
        self.assertFalse(rep_s["passed"])
        self.assertIn("seq_len", rep_s["mismatches"])

        bad_dt = {**base, "recurrent_dtype": "bf16"}
        rep_d = check_width_and_chunk_lock(base, bad_dt)
        self.assertFalse(rep_d["passed"])
        self.assertIn("recurrent_dtype", rep_d["mismatches"])


@unittest.skipIf(torch is None, "torch not installed")
class TestParityKvAndMtpEvaluators(unittest.TestCase):
    def test_disk_vs_ram_parity(self):
        cfg = {
            "seq_len": 4,
            "chunk_size": 4,
            "valid_vocab": 6,
            "recurrent_dtype": "torch.float32",
        }
        torch.manual_seed(0)
        ram1 = torch.randn(4, 8)
        ram2 = ram1 + 5e-4 * torch.randn(4, 8)
        disk_ok = ram1 + 8e-4 * torch.randn(4, 8)
        rep_ok = evaluate_disk_vs_ram_parity(
            ram1, ram2, disk_ok, cfg_ram=cfg, cfg_disk=cfg, valid_vocab=6
        )
        self.assertTrue(rep_ok["passed"])

        disk_bad = ram1 + 0.2
        rep_bad = evaluate_disk_vs_ram_parity(
            ram1, ram2, disk_bad, cfg_ram=cfg, cfg_disk=cfg, valid_vocab=6
        )
        self.assertFalse(rep_bad["passed"])

        rep_lock = evaluate_disk_vs_ram_parity(
            ram1,
            ram2,
            disk_ok,
            cfg_ram=cfg,
            cfg_disk={**cfg, "chunk_size": 2},
            valid_vocab=6,
        )
        self.assertFalse(rep_lock["passed"])
        self.assertFalse(rep_lock["width_chunk_lock"]["passed"])

        disk_nan = ram1.clone()
        disk_nan[0, 0] = float("nan")
        rep_nan = evaluate_disk_vs_ram_parity(
            ram1, ram2, disk_nan, cfg_ram=cfg, cfg_disk=cfg, valid_vocab=6
        )
        self.assertFalse(rep_nan["passed"])
        self.assertFalse(rep_nan["all_finite"])

    def test_kv_drift_separation(self):
        fp16 = torch.tensor(
            [
                [3.0, 1.0, 0.2, 0.0, 40.0],
                [0.1, 2.5, 0.4, -0.5, 40.0],
            ]
        )
        kv8 = fp16 + torch.tensor([[0.05, -0.02, 0.0, 0.0, 0.0], [0.0, 0.04, -0.03, 0.0, 0.0]])
        kv4 = fp16 + torch.tensor([[0.3, -0.25, 0.1, 0.0, 0.0], [0.15, -0.3, 0.2, 0.0, 0.0]])
        rep_ok = evaluate_kv_drift_separation(fp16, kv8, kv4, valid_vocab=4)
        self.assertTrue(rep_ok["passed"])
        self.assertLess(rep_ok["kv8_kl"], rep_ok["kv4_kl"])

        # Inverted drift (KV8 worse than KV4)
        rep_inv = evaluate_kv_drift_separation(fp16, kv4, kv8, valid_vocab=4)
        self.assertFalse(rep_inv["passed"])
        self.assertFalse(rep_inv["ordering_ok"])

        # Exploding KV8
        kv8_bad = fp16 + torch.tensor([[0.0, 5.0, 0.0, 0.0, 0.0], [5.0, 0.0, 0.0, 0.0, 0.0]])
        rep_exp = evaluate_kv_drift_separation(fp16, kv8_bad, kv8_bad, valid_vocab=4)
        self.assertFalse(rep_exp["passed"])

        # NaN KV4
        kv4_nan = kv4.clone()
        kv4_nan[1, 0] = float("nan")
        rep_nan = evaluate_kv_drift_separation(fp16, kv8, kv4_nan, valid_vocab=4)
        self.assertFalse(rep_nan["passed"])

    def test_sustained_mtp_turns(self):
        good = [{"turn": i + 1, "acceptance": 0.45, "tok_s": 82.0} for i in range(20)]
        rep_ok = evaluate_sustained_mtp_turns(good, min_turns=20)
        self.assertTrue(rep_ok["passed"])
        self.assertAlmostEqual(rep_ok["mean_acceptance"], 0.45, places=5)

        short = good[:12]
        self.assertFalse(evaluate_sustained_mtp_turns(short, min_turns=20)["passed"])

        with_nan = [dict(t) for t in good]
        with_nan[10]["has_nan"] = True
        rep_nan = evaluate_sustained_mtp_turns(with_nan, min_turns=20)
        self.assertFalse(rep_nan["passed"])
        self.assertEqual(rep_nan["nan_turns"], 1)

        collapsed = [dict(t) for t in good]
        for t in collapsed[-5:]:
            t["acceptance"] = 0.0
        rep_col = evaluate_sustained_mtp_turns(collapsed, min_turns=20)
        self.assertFalse(rep_col["passed"])
        self.assertTrue(rep_col["final5_collapsed"])


class TestFourStageProfilerAndCLI(unittest.TestCase):
    def test_profiler_parses_proc_status_and_nvidia_smi(self):
        fake_proc = subprocess.CompletedProcess(
            args=["nvidia-smi"],
            returncode=0,
            stdout="12288, 24576\n",
            stderr="",
        )
        with tempfile.TemporaryDirectory() as td:
            status_file = Path(td) / "status"
            status_file.write_text(
                "Name:\tpython\nVmHWM:\t 1048576 kB\nVmRSS:\t  524288 kB\n",
                encoding="utf-8",
            )
            with (
                mock.patch("hybrid_ptq.qa.profiler.shutil.which", return_value="nvidia-smi"),
                mock.patch("hybrid_ptq.qa.profiler.subprocess.run", return_value=fake_proc),
            ):
                used, total = query_nvidia_smi(0)
                self.assertEqual((used, total), (12288.0, 24576.0))
                rss, hwm = read_proc_mem_mib(status_file)
                self.assertAlmostEqual(rss, 512.0, places=3)
                self.assertAlmostEqual(hwm, 1024.0, places=3)

                prof = FourStageProfiler(device_index=0, proc_status_path=status_file)
                for stage in ("idle", "loaded", "prefill", "decode"):
                    prof.record(stage)
                summary = prof.summary()
                self.assertTrue(summary["stages_complete"])
                self.assertEqual(summary["peak_gpu_used_mib"], 12288.0)
                self.assertEqual(summary["peak_gpu_used_gib"], 12.0)
                self.assertEqual(summary["peak_host_vmhwm_mib"], 1024.0)
                self.assertEqual(summary["peak_host_vmhwm_gib"], 1.0)

        with mock.patch("hybrid_ptq.qa.profiler.shutil.which", return_value=None):
            self.assertEqual(query_nvidia_smi(0), (None, None))
        self.assertEqual(read_proc_mem_mib(Path("/nonexistent/status")), (None, None))

    def test_runner_help_returns_zero_without_torch(self):
        self.assertEqual(runner.main(["--help"]), 0)
        code = (
            "import sys; from hybrid_ptq.qa import runner; "
            "rc = runner.main(['--help']); "
            "bad = [m for m in ('torch','safetensors','transformers','exllamav3') if m in sys.modules]; "
            "raise SystemExit(0 if (rc == 0 and not bad) else 1)"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")

    def test_qa_package_ast_invariants(self):
        for py_file in sorted(QA_DIR.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), str(py_file))
            for stmt in tree.body:
                if isinstance(stmt, ast.Import):
                    for alias in stmt.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(
                            top,
                            ("torch", "safetensors", "transformers", "exllamav3"),
                            f"top-level import in {py_file.name}:{stmt.lineno}",
                        )
                elif isinstance(stmt, ast.ImportFrom) and stmt.module:
                    top = stmt.module.split(".")[0]
                    self.assertNotIn(
                        top,
                        ("torch", "safetensors", "transformers", "exllamav3"),
                        f"top-level import in {py_file.name}:{stmt.lineno}",
                    )
            for node in ast.walk(tree):
                if isinstance(node, ast.Assert):
                    self.fail(f"assert in {py_file.name}:{node.lineno}")
                if isinstance(node, ast.Call):
                    fn = node.func
                    name = (
                        fn.attr
                        if isinstance(fn, ast.Attribute)
                        else (fn.id if isinstance(fn, ast.Name) else "")
                    )
                    self.assertNotIn(
                        name,
                        ("write_text", "write_bytes", "save_file"),
                        f"raw write in {py_file.name}:{node.lineno}",
                    )


if __name__ == "__main__":
    unittest.main()
