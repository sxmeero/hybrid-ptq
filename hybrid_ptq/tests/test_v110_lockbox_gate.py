"""CPU unit tests for Lockbox Cluster-Bootstrap Gate v2 (v1.1.0 Batch 4, Goal 3)."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

from hybrid_ptq.core import accept_gate

REPO_ROOT = Path(__file__).resolve().parents[2]
DOMAINS = ("prose", "code", "math", "reasoning")


def _make_synthetic_cohort(
    rng: np.random.Generator,
    *,
    docs_per_domain: int = 50,
    true_rel_change: float = 0.0,
    doc_log_std: float = 0.12,
    prefix: str = "doc",
    long_every: int = 0,
) -> tuple[list[dict], list[dict]]:
    before: list[dict] = []
    after: list[dict] = []
    for dom in DOMAINS:
        base_kld = {"prose": 0.10, "code": 0.08, "math": 0.12, "reasoning": 0.11}[dom]
        for i in range(docs_per_domain):
            doc_id = f"{prefix}_{dom}_{i:04d}"
            tokens = int(rng.integers(256, 2049))
            b_mean = float(base_kld * np.exp(rng.normal(0.0, 0.25)))
            # Paired doc-level relative perturbation clustered at document granularity.
            rel_i = float(true_rel_change + rng.normal(0.0, doc_log_std))
            a_mean = max(0.0, b_mean * (1.0 + rel_i))
            b_entry = {
                "doc_id": doc_id,
                "domain": dom,
                "tokens": tokens,
                "kl_sum": b_mean * tokens,
            }
            a_entry = {
                "doc_id": doc_id,
                "domain": dom,
                "tokens": tokens,
                "kl_sum": a_mean * tokens,
            }
            if long_every > 0 and (i % long_every == 0):
                b_entry["is_long"] = True
                a_entry["is_long"] = True
            before.append(b_entry)
            after.append(a_entry)
    return before, after


class TestLockboxGateV2Math(unittest.TestCase):
    def test_token_weighted_ratio_of_means_unbalanced_lengths(self):
        # Short doc: 100 tokens, KL improves 0.50 -> 0.25 (sum 50 -> 25)
        # Long doc: 4000 tokens, KL worsens 0.10 -> 0.11 (sum 400 -> 440)
        # Unweighted doc mean would look improved (-20%), while true token-weighted ratio rises!
        before = [
            {"doc_id": "short", "domain": "prose", "tokens": 100, "kl_mean": 0.50},
            {"doc_id": "long", "domain": "prose", "tokens": 4000, "kl_sum": 400.0},
        ]
        # Intentionally reverse order to verify deterministic doc_id alignment.
        after = [
            {"doc_id": "long", "domain": "prose", "tokens": 4000, "kl_sum": 440.0},
            {"doc_id": "short", "domain": "prose", "tokens": 100, "kl_mean": 0.25},
        ]
        boot = accept_gate.stratified_cluster_bootstrap(before, after, n_boot=200, seed=7)
        expected_before = (50.0 + 400.0) / 4100.0
        expected_after = (25.0 + 440.0) / 4100.0
        expected_rel = (expected_after - expected_before) / expected_before
        self.assertAlmostEqual(boot["pooled"]["before_mean"], expected_before, places=12)
        self.assertAlmostEqual(boot["pooled"]["after_mean"], expected_after, places=12)
        self.assertAlmostEqual(boot["pooled"]["rel_change"], expected_rel, places=12)
        self.assertAlmostEqual(boot["pooled"]["rel_drop"], -expected_rel, places=12)
        self.assertGreater(boot["pooled"]["rel_change"], 0.0)
        self.assertEqual(boot["total_tokens"], 4100)
        self.assertEqual(boot["n_docs"], 2)

    def test_holm_bonferroni_exact_m1_and_m4(self):
        h1 = accept_gate.holm_bonferroni_adjust([0.03], alpha=0.05)
        self.assertEqual(h1["m"], 1)
        self.assertEqual(h1["adjusted_p_values"], [0.03])
        self.assertEqual(h1["rejected"], [True])

        # Unsorted p-values:
        # sorted: (idx=1: 0.010, *4=0.040), (idx=3: 0.015, *3=0.045),
        #         (idx=0: 0.025, *2=0.050), (idx=2: 0.040, *1=0.040 -> monotone max=0.050)
        h4 = accept_gate.holm_bonferroni_adjust([0.025, 0.010, 0.040, 0.015], alpha=0.05)
        self.assertEqual(h4["m"], 4)
        expected = [0.050, 0.040, 0.050, 0.045]
        for got, exp in zip(h4["adjusted_p_values"], expected, strict=True):
            self.assertAlmostEqual(got, exp, places=12)
        # Strict `< alpha`: 0.040 and 0.045 rejected; 0.050 not rejected.
        self.assertEqual(h4["rejected"], [False, True, False, True])

        with self.assertRaises(ValueError):
            accept_gate.holm_bonferroni_adjust([], alpha=0.05)
        with self.assertRaises(ValueError):
            accept_gate.holm_bonferroni_adjust([1.2], alpha=0.05)
        with self.assertRaises(ValueError):
            accept_gate.holm_bonferroni_adjust([0.02], alpha=1.0)

    def test_bootstrap_reproducible_and_chunked_large_stratum(self):
        rng = np.random.default_rng(11)
        before, after = _make_synthetic_cohort(
            rng, docs_per_domain=15, true_rel_change=-0.03, doc_log_std=0.04, long_every=3
        )
        r1 = accept_gate.stratified_cluster_bootstrap(before, after, n_boot=400, seed=99)
        r2 = accept_gate.stratified_cluster_bootstrap(before, after, n_boot=400, seed=99)
        self.assertEqual(r1, r2)
        self.assertIsNotNone(r1["long_subset"])
        self.assertEqual(r1["long_subset"]["n_docs"], 20)
        self.assertLess(r1["long_subset"]["point_rel_change"], 0.0)


class TestLockboxGateV2Calibration(unittest.TestCase):
    def test_monte_carlo_fwer_calibrated(self):
        rng = np.random.default_rng(202601)
        n_trials = 250
        false_positives = 0
        for trial in range(n_trials):
            before, after = _make_synthetic_cohort(
                rng, docs_per_domain=50, true_rel_change=0.0, doc_log_std=0.12
            )
            boot = accept_gate.stratified_cluster_bootstrap(
                before, after, n_boot=500, seed=10_000 + trial, alpha=0.05, n_finalists=1
            )
            if boot["pooled"]["upper_ci"] < 0.0:
                false_positives += 1
        fwer = false_positives / float(n_trials)
        self.assertLessEqual(
            fwer, 0.08, f"Empirical FWER too high: {fwer:.4f} ({false_positives}/{n_trials})"
        )

    def test_monte_carlo_power_at_minus_3pct(self):
        rng = np.random.default_rng(202602)
        n_trials = 100
        passes = 0
        for trial in range(n_trials):
            before, after = _make_synthetic_cohort(
                rng, docs_per_domain=50, true_rel_change=-0.03, doc_log_std=0.10
            )
            gate = accept_gate.lockbox_gate_v2(
                before,
                after,
                before_pooled_p999=4.0,
                after_pooled_p999=4.02,
                n_boot=500,
                seed=20_000 + trial,
                alpha=0.05,
                n_finalists=1,
            )
            if gate["passed"]:
                passes += 1
        power = passes / float(n_trials)
        self.assertGreaterEqual(
            power, 0.80, f"Empirical power too low: {power:.4f} ({passes}/{n_trials})"
        )


class TestLockboxGateV2RejectionsAndLeakage(unittest.TestCase):
    @staticmethod
    def _clean_pair(docs_per_domain: int = 30, rel_change: float = -0.04):
        rng = np.random.default_rng(42)
        return _make_synthetic_cohort(
            rng, docs_per_domain=docs_per_domain, true_rel_change=rel_change, doc_log_std=0.02
        )

    def test_individual_rejection_criteria(self):
        before, after = self._clean_pair(docs_per_domain=30, rel_change=-0.04)
        base = accept_gate.lockbox_gate_v2(
            before, after, before_pooled_p999=4.0, after_pooled_p999=4.04, n_boot=500, seed=1
        )
        self.assertTrue(base["passed"], base)

        # (a) p99.9 regresses +3% (> +2%)
        bad_p999 = accept_gate.lockbox_gate_v2(
            before, after, before_pooled_p999=4.0, after_pooled_p999=4.12, n_boot=500, seed=1
        )
        self.assertFalse(bad_p999["passed"])
        self.assertFalse(bad_p999["checks"]["p99_9_ok"])
        self.assertTrue(bad_p999["checks"]["pooled_ci_ok"])

        # (b) One domain point-regresses +1% (> +0.5%)
        after_dom_reg = [dict(d) for d in after]
        for b_doc, a_doc in zip(before, after_dom_reg, strict=True):
            if b_doc["domain"] == "code":
                a_doc["kl_sum"] = b_doc["kl_sum"] * 1.01
        bad_dom_pt = accept_gate.lockbox_gate_v2(
            before, after_dom_reg, before_pooled_p999=4.0, after_pooled_p999=4.0, n_boot=500, seed=1
        )
        self.assertFalse(bad_dom_pt["passed"])
        self.assertFalse(bad_dom_pt["checks"]["domain_point_ok"])

        # (c) One domain upper CI exceeds +5% while its point estimate stays <= +0.5%
        after_dom_var = [dict(d) for d in after]
        code_idx = 0
        for b_doc, a_doc in zip(before, after_dom_var, strict=True):
            if b_doc["domain"] == "code":
                # Symmetric +/-25% noise keeps mean ~0 but pushes 95% upper CI well above +5%.
                mult = 1.25 if (code_idx % 2 == 0) else 0.75
                a_doc["kl_sum"] = b_doc["kl_sum"] * mult
                code_idx += 1
        bad_dom_ci = accept_gate.lockbox_gate_v2(
            before, after_dom_var, before_pooled_p999=4.0, after_pooled_p999=4.0, n_boot=500, seed=1
        )
        self.assertFalse(bad_dom_ci["passed"])
        self.assertFalse(bad_dom_ci["checks"]["domain_upper_ci_ok"])
        self.assertGreater(bad_dom_ci["bootstrap"]["domains"]["code"]["upper_95_ci"], 0.05)

        # (d) Pooled rel_drop = 0.002 < 0.005 (CI < 0 since zero noise)
        after_tiny = [{**b_doc, "kl_sum": b_doc["kl_sum"] * 0.998} for b_doc in before]
        bad_drop = accept_gate.lockbox_gate_v2(
            before, after_tiny, before_pooled_p999=4.0, after_pooled_p999=4.0, n_boot=500, seed=1
        )
        self.assertFalse(bad_drop["passed"])
        self.assertTrue(bad_drop["checks"]["pooled_ci_ok"])
        self.assertFalse(bad_drop["checks"]["pooled_rel_drop_ok"])

        # (e) Fewer docs than min_docs
        bad_min = accept_gate.lockbox_gate_v2(
            before,
            after,
            before_pooled_p999=4.0,
            after_pooled_p999=4.0,
            n_boot=500,
            seed=1,
            min_docs=len(before) + 1,
        )
        self.assertFalse(bad_min["passed"])
        self.assertFalse(bad_min["checks"]["min_docs_ok"])

        # (f) require_long_drop fails when no long docs exist or long subset regresses
        bad_long_missing = accept_gate.lockbox_gate_v2(
            before,
            after,
            before_pooled_p999=4.0,
            after_pooled_p999=4.0,
            n_boot=500,
            seed=1,
            require_long_drop=True,
        )
        self.assertFalse(bad_long_missing["passed"])
        self.assertFalse(bad_long_missing["checks"]["long_subset_ok"])

        # (g) Validation errors: mismatched doc_id, duplicate doc_id, NaN, negative, token mismatch
        with self.assertRaises(ValueError):
            accept_gate.lockbox_gate_v2(
                before,
                [{**after[0], "doc_id": "wrong_id"}, *after[1:]],
                before_pooled_p999=4.0,
                after_pooled_p999=4.0,
                n_boot=200,
            )
        with self.assertRaises(ValueError):
            accept_gate.lockbox_gate_v2(
                [before[0], before[0], *before[2:]],
                after,
                before_pooled_p999=4.0,
                after_pooled_p999=4.0,
                n_boot=200,
            )
        with self.assertRaises(ValueError):
            accept_gate.lockbox_gate_v2(
                before,
                [{**after[0], "kl_sum": float("nan")}, *after[1:]],
                before_pooled_p999=4.0,
                after_pooled_p999=4.0,
                n_boot=200,
            )
        with self.assertRaises(ValueError):
            accept_gate.lockbox_gate_v2(
                before,
                [{**after[0], "kl_sum": -0.01}, *after[1:]],
                before_pooled_p999=4.0,
                after_pooled_p999=4.0,
                n_boot=200,
            )
        with self.assertRaises(ValueError):
            accept_gate.lockbox_gate_v2(
                before,
                [{**after[0], "tokens": after[0]["tokens"] + 1}, *after[1:]],
                before_pooled_p999=4.0,
                after_pooled_p999=4.0,
                n_boot=200,
            )

    def test_select_winner_then_lockbox_leakage_guard_and_disjoint_pass(self):
        rng = np.random.default_rng(77)
        sel_before, sel_a = _make_synthetic_cohort(
            rng, docs_per_domain=15, true_rel_change=-0.01, doc_log_std=0.01, prefix="sel"
        )
        _, sel_b = _make_synthetic_cohort(
            rng, docs_per_domain=15, true_rel_change=-0.05, doc_log_std=0.01, prefix="sel"
        )
        # Align sel_b docs exactly with sel_before doc_ids/tokens.
        sel_b = [{**b_doc, "kl_sum": b_doc["kl_sum"] * 0.95} for b_doc in sel_before]
        lock_before, lock_winner = _make_synthetic_cohort(
            rng, docs_per_domain=25, true_rel_change=-0.035, doc_log_std=0.02, prefix="lock"
        )
        candidates = [
            {"label": "cand_a", "selection_docs_after": sel_a},
            {"label": "cand_b", "selection_docs_after": sel_b},
        ]

        # Single overlapping doc_id must raise loudly before calling lockbox eval.
        leaked_lock = [{**lock_before[0], "doc_id": sel_before[0]["doc_id"]}, *lock_before[1:]]
        called: list[str] = []

        def eval_fn(cand):
            called.append(cand["label"])
            return lock_winner, 4.02

        with self.assertRaises(ValueError):
            accept_gate.select_winner_then_lockbox(
                candidates,
                sel_before,
                leaked_lock,
                eval_fn,
                before_lockbox_p999=4.0,
                lockbox_kwargs={"n_boot": 400, "seed": 5},
            )
        self.assertEqual(called, [])

        # Disjoint splits: M_lockbox = 1 calls evaluate_lockbox_fn strictly on cand_b.
        res = accept_gate.select_winner_then_lockbox(
            candidates,
            sel_before,
            lock_before,
            eval_fn,
            before_lockbox_p999=4.0,
            lockbox_kwargs={"n_boot": 400, "seed": 5},
            max_finalists=1,
        )
        self.assertEqual(called, ["cand_b"])
        self.assertTrue(res["passed"], res)
        self.assertEqual(res["n_finalists"], 1)
        self.assertEqual(res["selected_winner"]["label"], "cand_b")
        self.assertEqual(res["holm"]["m"], 1)
        self.assertEqual(res["selection_ranking"][0]["label"], "cand_b")

        # Multi-finalist path (M = 2): runs Holm-Bonferroni across finalists.
        called.clear()
        res2 = accept_gate.select_winner_then_lockbox(
            candidates,
            sel_before,
            lock_before,
            eval_fn,
            before_lockbox_p999=4.0,
            lockbox_kwargs={"n_boot": 400, "seed": 5},
            max_finalists=2,
        )
        self.assertEqual(called, ["cand_b", "cand_a"])
        self.assertEqual(res2["n_finalists"], 2)
        self.assertEqual(res2["holm"]["m"], 2)
        self.assertTrue(res2["passed"])

    def test_no_torch_import_in_accept_gate(self):
        script = (
            "import sys; "
            "from hybrid_ptq.core import accept_gate; "
            "docs_b = [{'doc_id': f'd{i}', 'domain': 'prose', 'tokens': 128, 'kl_mean': 0.1} for i in range(10)]; "
            "docs_a = [{'doc_id': f'd{i}', 'domain': 'prose', 'tokens': 128, 'kl_mean': 0.095} for i in range(10)]; "
            "res = accept_gate.lockbox_gate_v2(docs_b, docs_a, before_pooled_p999=2.0, after_pooled_p999=2.0, n_boot=200, seed=3); "
            "assert res['passed'] is True; "
            "assert 'torch' not in sys.modules, f'torch imported: {[k for k in sys.modules if k.startswith(\"torch\")]}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(REPO_ROOT),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")


if __name__ == "__main__":
    unittest.main()
