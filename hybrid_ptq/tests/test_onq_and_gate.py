"""CPU unit tests for OnQ math, stable recovery config, accept gate, calibration, export."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from hybrid_ptq.core import accept_gate, calibrate, export_stock, fp32_state
from hybrid_ptq.core import onq_trainer as ot


class TestEXL3SVH(unittest.TestCase):
    def test_svh_matches_autograd_in_out_layout(self):
        torch.manual_seed(7)
        B, T, k, out = 2, 5, 16, 12
        W = torch.randn(k, out, dtype=torch.float64)
        bias = torch.randn(out, dtype=torch.float64)
        layer = ot.DenseUnitLayer(W, bias)
        x = torch.randn(B, T, k, dtype=torch.float64, requires_grad=True)
        svh = (torch.rand(out, dtype=torch.float64) + 0.5).requires_grad_(True)
        y = ot.EXL3SVHFunction.apply(x, layer, svh)
        g = torch.randn_like(y)
        (y * g).sum().backward()
        x2 = x.detach().clone().requires_grad_(True)
        s2 = svh.detach().clone().requires_grad_(True)
        y_ref = (x2 @ W) * s2 + bias
        (y_ref * g).sum().backward()
        self.assertTrue(torch.allclose(y, y_ref, atol=1e-12))
        self.assertTrue(torch.allclose(x.grad, x2.grad, atol=1e-10))
        self.assertTrue(torch.allclose(svh.grad, s2.grad, atol=1e-10))
        # orientation: x @ W, not x @ W.T
        W_sq = torch.randn(k, k, dtype=torch.float64)
        x_sq = torch.randn(2, 3, k, dtype=torch.float64, requires_grad=True)
        s_sq = torch.ones(k, dtype=torch.float64, requires_grad=True)
        y_sq = ot.EXL3SVHFunction.apply(x_sq, ot.DenseUnitLayer(W_sq), s_sq)
        self.assertTrue(torch.allclose(y_sq, x_sq @ W_sq, atol=1e-12))
        self.assertFalse(torch.allclose(y_sq, x_sq @ W_sq.t(), atol=1e-3))
        (y_sq * torch.randn_like(y_sq)).sum().backward()

    def test_bias_not_scaled_and_grad_svh_sum(self):
        k, out = 8, 6
        W = torch.zeros(k, out)
        bias = torch.arange(out, dtype=torch.float32) + 1.0
        x = torch.zeros(1, 3, k)
        svh = torch.full((out,), 2.0, requires_grad=True)
        y = ot.EXL3SVHFunction.apply(x, ot.DenseUnitLayer(W, bias), svh)
        self.assertTrue(torch.allclose(y[0, 0], bias))
        y.sum().backward()
        self.assertTrue(torch.allclose(svh.grad, torch.zeros(out)))
        torch.manual_seed(8)
        B, T, k, out = 3, 4, 10, 7
        W = torch.randn(k, out)
        x = torch.randn(B, T, k)
        svh = torch.ones(out, requires_grad=True)
        y = ot.EXL3SVHFunction.apply(x, ot.DenseUnitLayer(W), svh)
        g = torch.randn_like(y)
        (y * g).sum().backward()
        expected = (g * (x @ W)).sum(dim=(0, 1))
        self.assertTrue(torch.allclose(svh.grad, expected, atol=1e-5))

    def test_suh_mult_fold_and_grads(self):
        torch.manual_seed(31)
        B, T, k, out = 2, 4, 12, 9
        W = torch.randn(k, out, dtype=torch.float64)
        layer = ot.DenseUnitLayer(W)
        x = torch.randn(B, T, k, dtype=torch.float64, requires_grad=True)
        suh_mult = (torch.rand(k, dtype=torch.float64) + 0.5).requires_grad_(True)
        svh = (torch.rand(out, dtype=torch.float64) + 0.5).requires_grad_(True)
        y = ot.EXL3SVHFunction.apply(x * suh_mult, layer, svh)
        g = torch.randn_like(y)
        (y * g).sum().backward()
        x2 = x.detach().clone().requires_grad_(True)
        sm2 = suh_mult.detach().clone().requires_grad_(True)
        sv2 = svh.detach().clone().requires_grad_(True)
        y_ref = ((x2 * sm2) @ W) * sv2
        (y_ref * g).sum().backward()
        self.assertTrue(torch.allclose(y, y_ref, atol=1e-12))
        self.assertTrue(torch.allclose(x.grad, x2.grad, atol=1e-10))
        self.assertTrue(torch.allclose(suh_mult.grad, sm2.grad, atol=1e-10))
        self.assertTrue(torch.allclose(svh.grad, sv2.grad, atol=1e-10))
        # fold parity: folding suh_mult into W (equivalent to suh * suh_mult in EXL3) matches
        W_fold = W * suh_mult.detach().unsqueeze(1)
        y_fold = ot.EXL3SVHFunction.apply(x.detach(), ot.DenseUnitLayer(W_fold), svh.detach())
        self.assertTrue(torch.allclose(y.detach(), y_fold, atol=1e-10))

    def test_folded_suh_vector_matches_exl3_semantics(self):
        # EXL3 applies suh per input channel: y = (x * suh_mult) @ (W * suh[:, None]) * svh
        torch.manual_seed(41)
        k, out = 10, 6
        x = torch.randn(3, k)
        suh = torch.rand(k) + 0.5
        suh_mult = torch.rand(k) + 0.5
        W = torch.randn(k, out)
        svh = torch.rand(out) + 0.5
        y_ours = (x * suh_mult.to(x.dtype)) @ (W * suh.unsqueeze(1)) * svh
        folded = export_stock.fold_suh(suh, suh_mult)
        self.assertTrue(torch.allclose((x * folded) @ W * svh, y_ours, atol=1e-5))
        # fp16 export preserves < 2e-2 absolute error on these unit-scale tensors
        suh16 = suh.half()
        folded16 = export_stock.fold_suh(suh16, suh_mult)
        self.assertTrue(torch.allclose((x * folded16.float()) @ W * svh, y_ours, atol=2e-2))


class TestChunkedDynamicKL(unittest.TestCase):
    def _targets(self, logits, topk=8):
        lp = torch.log_softmax(logits.float(), dim=-1)
        top_lp, top_i = torch.topk(lp, k=topk, dim=-1)
        tail = torch.clamp(1.0 - top_lp.exp().sum(-1), min=1e-9)
        return top_i, top_lp, tail

    def test_dynamic_kl_self_zero_and_mask(self):
        torch.manual_seed(9)
        T, V = 6, 32
        logits = torch.randn(T, V)
        idx, lp, tail = self._targets(logits, topk=V)
        _rl, kl, _mask = ot.dynamic_kl_from_logits(logits, idx, lp, tail)
        self.assertTrue(torch.allclose(kl, torch.zeros_like(kl), atol=1e-4), kl)
        m = torch.tensor([1, 0, 1, 0, 1, 1], dtype=torch.bool)
        _rl, _kl2, mask2 = ot.dynamic_kl_from_logits(logits, idx, lp, tail, gen_mask=m)
        self.assertEqual(int(mask2.sum().item()), 4)

    def test_reverse_kl_student_topk_nonneg_and_dense_direction(self):
        torch.manual_seed(24)
        T, V, kt, ks = 4, 12, 4, 4
        t_logits = torch.randn(T, V) * 2.0
        top_t = t_logits.topk(kt, dim=-1).indices
        for row in range(T):
            mask = torch.ones(V, dtype=torch.bool)
            mask[top_t[row]] = False
            t_logits[row, mask] = -6.0
        s_logits = torch.randn(T, V) * 2.0
        lp_t = torch.log_softmax(t_logits, dim=-1)
        top_lp, top_i = torch.topk(lp_t, k=kt, dim=-1)
        tail = torch.clamp(1.0 - top_lp.exp().sum(-1), min=1e-9)

        def dense_loss(sl):
            lp_q = torch.log_softmax(sl.float(), dim=-1)
            p = torch.softmax(t_logits.float(), dim=-1)
            q = lp_q.exp()
            alpha = (p / (p + q + 1e-9)).detach()
            return (
                alpha * p * (p.clamp_min(1e-12).log() - lp_q)
                + (1.0 - alpha) * q * (lp_q - p.clamp_min(1e-12).log())
            ).sum()

        for st in (0, ks):
            s = s_logits.detach().clone().requires_grad_(True)
            row_loss, kl, _m = ot.dynamic_kl_from_logits(s, top_i, top_lp, tail, student_topk=st)
            self.assertTrue(torch.isfinite(row_loss).all())
            self.assertTrue(torch.all(row_loss >= -1e-6), f"negative dynamic KL: {row_loss}")
            self.assertTrue(torch.all(kl >= -1e-6), f"negative forward KL: {kl}")
            row_loss.sum().backward()
            sr = s_logits.detach().clone().requires_grad_(True)
            dense_loss(sr).backward()
            cos = torch.nn.functional.cosine_similarity(
                s.grad.flatten(), sr.grad.flatten(), dim=0
            ).item()
            self.assertGreater(cos, 0.90, f"student_topk={st} grad cosine {cos}")
            if st > 0:
                s_top = s_logits.topk(ks, dim=-1).indices
                nondup = ~(s_top.unsqueeze(-1) == top_i.unsqueeze(1)).any(dim=-1)
                self.assertTrue(nondup.any())
                g_ours = s.grad.gather(1, s_top)[nondup]
                g_dense = sr.grad.gather(1, s_top)[nondup]
                self.assertTrue(torch.all(torch.sign(g_ours) == torch.sign(g_dense)))
                cos_nd = torch.nn.functional.cosine_similarity(
                    g_ours.flatten(), g_dense.flatten(), dim=0
                ).item()
                self.assertGreater(cos_nd, 0.99, f"non-teacher grad cosine {cos_nd}")

    def test_chunked_forward_backward_matches_full(self):
        torch.manual_seed(10)
        T, H, V = 96, 12, 40
        W = torch.randn(H, V, dtype=torch.float64)
        svh = (torch.rand(V, dtype=torch.float64) + 0.5).requires_grad_(True)
        hidden = torch.randn(T, H, dtype=torch.float64, requires_grad=True)
        t_logits = torch.randn(T, V, dtype=torch.float64)
        idx, lp, tail = self._targets(t_logits, topk=10)
        mask = torch.ones(T, dtype=torch.bool)
        mask[::7] = False
        h2 = hidden.detach().clone().requires_grad_(True)
        s2 = svh.detach().clone().requires_grad_(True)
        logits_full = h2 @ W * s2
        rl, _, m = ot.dynamic_kl_from_logits(logits_full, idx, lp, tail, mask, student_topk=4)
        full_loss = (rl * m.double()).sum() / m.sum()
        full_loss.backward()
        max_rows = [0]
        h3 = hidden.detach().clone().requires_grad_(True)
        s3 = svh.detach().clone().requires_grad_(True)

        def project(h):
            max_rows[0] = max(max_rows[0], h.shape[0])
            return h @ W * s3

        out = ot.chunked_dynamic_kl_backward(
            h3,
            project,
            idx,
            lp,
            tail,
            gen_mask=mask,
            chunk_size=16,
            student_topk=4,
            do_backward=True,
        )
        self.assertLessEqual(max_rows[0], 16)
        self.assertAlmostEqual(out["loss_mean"], float(full_loss.item()), delta=1e-4)
        self.assertTrue(torch.allclose(h3.grad, h2.grad, atol=1e-10))
        self.assertTrue(torch.allclose(s3.grad, s2.grad, atol=1e-10))

    def test_chunked_lm_head_function_grads_and_bounded(self):
        torch.manual_seed(13)
        T, H, V = 96, 12, 40
        W = torch.randn(H, V, dtype=torch.float64)
        svh = (torch.rand(V, dtype=torch.float64) + 0.5).requires_grad_(True)
        hidden = torch.randn(T, H, dtype=torch.float64, requires_grad=True)
        t_logits = torch.randn(T, V, dtype=torch.float64)
        idx, lp, tail = self._targets(t_logits, topk=10)
        mask = torch.ones(T, dtype=torch.bool)
        mask[::5] = False
        h2 = hidden.detach().clone().requires_grad_(True)
        s2 = svh.detach().clone().requires_grad_(True)
        logits_full = h2 @ W * s2
        rl, _, m = ot.dynamic_kl_from_logits(logits_full, idx, lp, tail, mask, student_topk=4)
        full_mean = (rl * m.double()).sum() / m.sum()
        full_mean.backward()

        class RecLayer(ot.DenseUnitLayer):
            def __init__(self, w):
                super().__init__(w)
                self.max_rows = 0

            def forward_unit(self, x):
                self.max_rows = max(self.max_rows, x.shape[0])
                return super().forward_unit(x)

        layer = RecLayer(W)
        h3 = hidden.detach().clone().requires_grad_(True)
        s3 = svh.detach().clone().requires_grad_(True)
        metrics = {}
        loss = ot.chunked_lm_head_dynamic_kl(
            h3,
            layer,
            s3,
            idx,
            lp,
            tail,
            mask,
            chunk_size=16,
            student_topk=4,
            loss_scale=1.0,
            metrics=metrics,
        )
        loss.backward()
        self.assertLessEqual(layer.max_rows, 16)
        self.assertAlmostEqual(float(loss.item()), float(full_mean.item()), delta=1e-4)
        self.assertAlmostEqual(metrics["loss_mean"], float(full_mean.item()), delta=1e-4)
        self.assertTrue(torch.allclose(h3.grad, h2.grad, atol=1e-4))
        self.assertTrue(torch.allclose(s3.grad, s2.grad, atol=1e-4))

    def test_chunked_lm_head_suh_mult_grads(self):
        torch.manual_seed(25)
        T, H, V = 64, 12, 40
        W = torch.randn(H, V, dtype=torch.float64)
        svh = (torch.rand(V, dtype=torch.float64) + 0.5).requires_grad_(True)
        suh_mult = (torch.rand(H, dtype=torch.float64) + 0.5).requires_grad_(True)
        hidden = torch.randn(T, H, dtype=torch.float64, requires_grad=True)
        t_logits = torch.randn(T, V, dtype=torch.float64)
        idx, lp, tail = self._targets(t_logits, topk=10)
        mask = torch.ones(T, dtype=torch.bool)
        mask[::6] = False
        h2 = hidden.detach().clone().requires_grad_(True)
        s2 = svh.detach().clone().requires_grad_(True)
        m2 = suh_mult.detach().clone().requires_grad_(True)
        logits_full = (h2 * m2) @ W * s2
        rl, _, m = ot.dynamic_kl_from_logits(logits_full, idx, lp, tail, mask, student_topk=4)
        ((rl * m.double()).sum() / m.sum()).backward()
        layer = ot.DenseUnitLayer(W)
        h3 = hidden.detach().clone().requires_grad_(True)
        s3 = svh.detach().clone().requires_grad_(True)
        m3 = suh_mult.detach().clone().requires_grad_(True)
        loss = ot.chunked_lm_head_dynamic_kl(
            h3,
            layer,
            s3,
            idx,
            lp,
            tail,
            mask,
            chunk_size=16,
            student_topk=4,
            loss_scale=1.0,
            suh_mult=m3,
        )
        loss.backward()
        self.assertTrue(torch.allclose(h3.grad, h2.grad, atol=1e-4))
        self.assertTrue(torch.allclose(s3.grad, s2.grad, atol=1e-4))
        self.assertTrue(torch.allclose(m3.grad, m2.grad, atol=1e-4))

    def test_chunked_eval_matches_and_mask_not_diluted(self):
        torch.manual_seed(11)
        T, H, V = 50, 8, 30
        W = torch.randn(H, V)
        hidden = torch.randn(T, H)
        t_logits = torch.randn(T, V)
        idx, lp, tail = self._targets(t_logits, topk=10)
        mask = torch.ones(T, dtype=torch.bool)
        mask[:5] = False
        full = ot.chunked_kld_eval(hidden, lambda h: h @ W, idx, lp, tail, mask, chunk_size=T)
        chunked = ot.chunked_kld_eval(hidden, lambda h: h @ W, idx, lp, tail, mask, chunk_size=13)
        self.assertAlmostEqual(full["kl_summary"]["mean"], chunked["kl_summary"]["mean"], places=10)
        self.assertAlmostEqual(full["top1"], chunked["top1"], places=10)
        _, row_kl, mm = ot.dynamic_kl_from_logits(hidden @ W, idx, lp, tail, mask, student_topk=0)
        expect = float(row_kl[mm].mean().item())
        self.assertEqual(chunked["kl_summary"]["count"], int(mask.sum().item()))
        self.assertAlmostEqual(chunked["kl_summary"]["mean"], expect, places=6)
        eval_sets = {
            "d": [
                {
                    "input_ids": torch.zeros(T, dtype=torch.long),
                    "idx": idx,
                    "logp": lp,
                    "tail": tail,
                    "gen_mask": mask,
                }
            ]
        }
        dom = ot.evaluate_domains(lambda ids: hidden, lambda h: h @ W, eval_sets, chunk_size=4)
        self.assertEqual(dom["domains"]["d"]["count"], int(mask.sum().item()))
        self.assertAlmostEqual(dom["pooled"]["mean"], expect, places=6)


class TestGateAndRecover(unittest.TestCase):
    @staticmethod
    def _eval(mean=0.1, p999=4.0, top1=0.9, domains=None):
        domains = domains or {"prose": mean * 0.9, "code": mean * 0.8, "math": mean}
        return {
            "pooled": {
                "mean": mean,
                "median": mean / 3,
                "p99": mean * 4,
                "p99_9": p999,
                "max": p999 * 3,
                "count": 1000,
                "top1": top1,
            },
            "domains": {
                d: {"mean": v, "p99_9": p999, "max": p999 * 3, "top1": top1, "count": 300}
                for d, v in domains.items()
            },
        }

    def test_strict_gate(self):
        before = self._eval(
            mean=0.100, p999=4.00, top1=0.900, domains={"prose": 0.09, "code": 0.08, "math": 0.10}
        )
        good = self._eval(
            mean=0.095,
            p999=4.05,
            top1=0.902,
            domains={"prose": 0.085, "code": 0.078, "math": 0.096},
        )
        g = accept_gate.strict_gate(before, good)
        self.assertTrue(g["passed"], g)
        # p99.9 regression > +2% fails
        bad_tail = self._eval(
            mean=0.095,
            p999=4.10,
            top1=0.902,
            domains={"prose": 0.085, "code": 0.078, "math": 0.096},
        )
        self.assertFalse(accept_gate.strict_gate(before, bad_tail)["passed"])
        # top1 regression fails
        bad_top1 = self._eval(
            mean=0.095,
            p999=4.05,
            top1=0.899,
            domains={"prose": 0.085, "code": 0.078, "math": 0.096},
        )
        self.assertFalse(accept_gate.strict_gate(before, bad_top1)["passed"])
        # one domain regresses fails strict all-domains
        bad_dom = self._eval(
            mean=0.095,
            p999=4.05,
            top1=0.902,
            domains={"prose": 0.085, "code": 0.081, "math": 0.096},
        )
        self.assertFalse(accept_gate.strict_gate(before, bad_dom)["passed"])
        # mean not dropping fails
        bad_mean = self._eval(
            mean=0.1001, p999=4.0, top1=0.91, domains={"prose": 0.089, "code": 0.079, "math": 0.099}
        )
        self.assertFalse(accept_gate.strict_gate(before, bad_mean)["passed"])

    def test_alpha_blend_and_fallback(self):
        orig = {
            "svh": {"a": torch.tensor([1.0, 2.0])},
            "suh_mult": {"a": torch.tensor([1.0, 1.0])},
            "norms": {"n": torch.tensor([0.5])},
        }
        trained = {
            "svh": {"a": torch.tensor([3.0, 4.0])},
            "suh_mult": {"a": torch.tensor([1.2, 0.8])},
            "norms": {"n": torch.tensor([0.9])},
        }
        blended = accept_gate.blend_params(orig, trained, 0.5)
        self.assertTrue(torch.allclose(blended["svh"]["a"], torch.tensor([2.0, 3.0])))
        self.assertTrue(torch.allclose(blended["suh_mult"]["a"], torch.tensor([1.1, 0.9])))
        self.assertTrue(torch.allclose(blended["norms"]["n"], torch.tensor([0.7])))

        before = self._eval(
            mean=0.100, p999=4.00, top1=0.900, domains={"prose": 0.09, "code": 0.08, "math": 0.10}
        )
        # alpha=1 regresses p99.9; alpha=0.75 passes
        evals = {
            1.0: self._eval(
                mean=0.094,
                p999=4.20,
                top1=0.905,
                domains={"prose": 0.085, "code": 0.075, "math": 0.094},
            ),
            0.75: self._eval(
                mean=0.097,
                p999=4.02,
                top1=0.902,
                domains={"prose": 0.088, "code": 0.078, "math": 0.097},
            ),
            0.5: self._eval(
                mean=0.099,
                p999=4.00,
                top1=0.901,
                domains={"prose": 0.089, "code": 0.079, "math": 0.099},
            ),
        }
        applied = {}
        cur_alpha = {"v": None}

        def apply_fn(params):
            applied["svh"] = params["svh"]["a"].clone()

        def eval_fn():
            return evals[cur_alpha["v"]]

        # wrap apply_fn to record alpha by inspecting svh value [1+2*alpha, 2+2*alpha]
        def apply_wrap(params):
            apply_fn(params)
            cur_alpha["v"] = (float(applied["svh"][0]) - 1.0) / 2.0

        res = accept_gate.select_alpha_with_fallback(
            eval_fn,
            apply_wrap,
            orig,
            trained,
            before,
            alphas=(1.0, 0.75, 0.5),
        )
        self.assertTrue(res["passed"])
        self.assertAlmostEqual(res["selected_alpha"], 0.75)
        self.assertTrue(torch.allclose(applied["svh"], torch.tensor([2.5, 3.5])))
        self.assertEqual(len(res["evaluations"]), 2)

        # none pass -> passed False, orig params restored
        for a in evals:
            evals[a] = self._eval(
                mean=0.101,
                p999=4.01,
                top1=0.90,
                domains={"prose": 0.09, "code": 0.08, "math": 0.10},
            )
        res2 = accept_gate.select_alpha_with_fallback(
            eval_fn,
            apply_wrap,
            orig,
            trained,
            before,
            alphas=(1.0, 0.75, 0.5),
        )
        self.assertFalse(res2["passed"])
        self.assertAlmostEqual(res2["selected_alpha"], 1.0)
        self.assertTrue(torch.allclose(applied["svh"], orig["svh"]["a"]))

    def test_recover_config_validation(self):
        ot.RecoverConfig(lr_svh=2.5e-4, grad_clip=0.5, seq_cap=4096, chunk_len=4096).validate()
        # B11 fix (v1.1.0 Goal 3): seq_cap > 4096 allowed with chunk_len <= 4096 (warm-state TBPTT)
        ot.RecoverConfig(lr_svh=2.5e-4, grad_clip=0.5, seq_cap=16384, chunk_len=4096).validate()
        with self.assertRaises(ValueError):
            ot.RecoverConfig(lr_svh=6e-4).validate()
        with self.assertRaises(ValueError):
            ot.RecoverConfig(grad_clip=1.0).validate()
        with self.assertRaises(ValueError):
            ot.RecoverConfig(chunk_len=8192).validate()
        # warmup + cosine schedule starts small and decays to ~0
        self.assertLess(ot.cosine_lr(0, 80, 2.5e-4, 0.08), 2.5e-4)
        self.assertLess(ot.cosine_lr(79, 80, 2.5e-4, 0.08), 1e-5)
        self.assertEqual(ot.choose_seq_cap(24.0, None, 16384), 4096)
        self.assertEqual(ot.choose_seq_cap(48.0, 30.0, 16384), 16384)


class TestCalibrateAndHessian(unittest.TestCase):
    def test_deterministic_lock(self):
        prev_det = torch.are_deterministic_algorithms_enabled()
        prev_cudnn_det = (
            torch.backends.cudnn.deterministic if hasattr(torch.backends, "cudnn") else None
        )
        prev_cudnn_bench = (
            torch.backends.cudnn.benchmark if hasattr(torch.backends, "cudnn") else None
        )
        try:
            rec = calibrate.set_deterministic(123)
            self.assertEqual(rec["seed"], 123)
            a = torch.randn(4)
            calibrate.set_deterministic(123)
            b = torch.randn(4)
            self.assertTrue(torch.equal(a, b))
        finally:
            try:
                torch.use_deterministic_algorithms(prev_det)
            except Exception:
                pass
            if hasattr(torch.backends, "cudnn"):
                if prev_cudnn_det is not None:
                    torch.backends.cudnn.deterministic = prev_cudnn_det
                if prev_cudnn_bench is not None:
                    torch.backends.cudnn.benchmark = prev_cudnn_bench

    def test_teacher_parity_lock(self):
        idx = torch.arange(8).view(4, 2)
        idx[:, 1] = torch.tensor([10, 11, 12, 13])
        logp = torch.log_softmax(
            torch.tensor(
                [
                    [0.0, 0.0, 3.0, 0.0],
                    [2.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 2.0],
                ]
            ),
            dim=-1,
        )[:, :2]
        rec = calibrate.verify_teacher_parity(idx, logp, idx, logp + 0.001)
        self.assertTrue(rec["passed"])
        self.assertAlmostEqual(rec["top1_agree"], 1.0)
        bad_idx = idx.clone()
        bad_idx[0, 0] = 99
        bad_idx[1, 0] = 99
        bad_idx[2, 0] = 99  # top1 0.25 < 0.95
        with self.assertRaises(RuntimeError):
            calibrate.verify_teacher_parity(bad_idx, logp, idx, logp)
        with self.assertRaises(RuntimeError):
            calibrate.verify_teacher_parity(idx, logp + 0.5, idx, logp)  # MAE > 0.015

    def test_hessian_pack_unpack_roundtrip(self):
        torch.manual_seed(5)
        k = 17
        H = torch.randn(k, k)
        H = H + H.t()
        iu = torch.triu_indices(k, k)
        packed = H[iu[0], iu[1]].contiguous()
        H2 = calibrate.unpack_hessian_upper(packed)
        self.assertTrue(torch.allclose(H, H2, atol=1e-6))
        with self.assertRaises(ValueError):
            calibrate.unpack_hessian_upper(torch.zeros(5))

    def test_hessian_filename_mapping(self):
        self.assertEqual(
            calibrate.hessian_filename("model.language_model.layers.5.mlp.up_proj"),
            (5, "model.language_model.layers.5.post_attention.input.safetensors"),
        )
        self.assertEqual(
            calibrate.hessian_filename("model.language_model.layers.12.linear_attn.in_proj_qkv"),
            (12, "model.language_model.layers.12.input.safetensors"),
        )
        self.assertEqual(
            calibrate.hessian_filename("lm_head"),
            ("head", "lm_head.input.safetensors"),
        )
        with self.assertRaises(KeyError):
            calibrate.hessian_filename("mtp.fc")

    def test_fit_prior_from_probe(self):
        results = {
            "model_dir": "p1",
            "golden_dir": "public",
            "proxy_log": "log",
            "n_docs": 32,
            "positions": 1000,
            "swap_bits": 2.0,
            "base_kld": {"mean": 0.06, "median": 0.02, "p99": 0.5, "p99_9": 2.0, "max": 10.0},
            "swaps": [
                {
                    "role": "mlp_up_gate",
                    "bucket": "early",
                    "layer": 10,
                    "delta_kld": 0.0006,
                    "delta_per_proxy": 6.0,
                },
                {
                    "role": "mlp_up_gate",
                    "bucket": "mid",
                    "layer": 32,
                    "delta_kld": 0.0012,
                    "delta_per_proxy": 12.0,
                },
                {
                    "role": "mlp_up_gate",
                    "bucket": "late",
                    "layer": 50,
                    "delta_kld": 0.0018,
                    "delta_per_proxy": 18.0,
                },
                {
                    "role": "attn_kv",
                    "bucket": "early",
                    "layer": 7,
                    "delta_kld": 0.0030,
                    "delta_per_proxy": 30.0,
                },
                {
                    "role": "attn_kv",
                    "bucket": "mid",
                    "layer": 31,
                    "delta_kld": 0.0060,
                    "delta_per_proxy": 60.0,
                },
                {
                    "role": "attn_kv",
                    "bucket": "late",
                    "layer": 55,
                    "delta_kld": 0.0090,
                    "delta_per_proxy": 90.0,
                },
            ],
        }
        prior_path = Path(__file__).resolve().parents[1] / "priors" / "qwen3_hybrid.json"
        prior = (
            json.loads(prior_path.read_text())
            if prior_path.exists()
            else {
                "role_weights": {"attn_kv": 1.5, "mlp_up_gate": 0.7},
                "depth_curve": {"knots_u": [0.0, 1.0], "mult": [3.2, 2.0]},
            }
        )
        fit = calibrate.fit_prior_from_probe(results, prior)
        self.assertGreater(
            fit["role_weights_empirical"]["attn_kv"], fit["role_weights_empirical"]["mlp_up_gate"]
        )
        self.assertEqual(fit["n_swaps"], 6)
        new_prior = calibrate.apply_fit_to_prior(prior, fit, results)
        self.assertEqual(new_prior["probe"]["status"], "locked")
        self.assertIn("attn_kv", new_prior["role_weights"])
        self.assertGreater(
            new_prior["role_weights"]["attn_kv"], new_prior["role_weights"]["mlp_up_gate"]
        )

    def test_fit_prior_uses_per_param_sensitivity_when_params_weighted(self):
        # attn_kv has tiny params and tiny proxy sum: delta/proxy is moderate, but
        # delta/(params/1e8) is the highest per-parameter KLD sensitivity.
        results = {
            "swaps": [
                {
                    "role": "attn_kv",
                    "bucket": "pooled",
                    "layer": [15, 31, 51],
                    "params": 31457280,
                    "delta_kld": 0.0012288,
                    "delta_per_proxy": 0.0257,
                },
                {
                    "role": "ssm_gate",
                    "bucket": "pooled",
                    "layer": [14, 33, 52],
                    "params": 94371840,
                    "delta_kld": 0.0012301,
                    "delta_per_proxy": 0.1578,
                },
                {
                    "role": "ssm_in",
                    "bucket": "pooled",
                    "layer": [14, 33, 52],
                    "params": 157286400,
                    "delta_kld": 0.0000841,
                    "delta_per_proxy": 0.0043,
                },
                {
                    "role": "mlp_down",
                    "bucket": "pooled",
                    "layer": [14, 32, 52],
                    "params": 267386880,
                    "delta_kld": 0.0004018,
                    "delta_per_proxy": 0.0065,
                },
                {
                    "role": "attn_qo",
                    "bucket": "pooled",
                    "layer": [15, 31, 51],
                    "params": 283115520,
                    "delta_kld": 0.0013690,
                    "delta_per_proxy": 0.0282,
                },
            ],
        }
        prior = {
            "family_calibration": True,
            "params_weight_power": 1.0,
            "role_weights": {},
            "depth_curve": {"knots_u": [0.0, 1.0], "mult": [1.0, 1.0]},
        }
        fit = calibrate.fit_prior_from_probe(results, prior, n_layers=64)
        self.assertEqual(fit["sensitivity_metric"], "delta_per_param")
        rw = fit["role_weights_empirical"]
        self.assertEqual(max(rw, key=rw.get), "attn_kv")
        self.assertLess(rw["ssm_in"], rw["mlp_down"])
        self.assertLess(rw["mlp_down"], rw["attn_kv"])


class TestFP32State(unittest.TestCase):
    def test_cast_inspect_assert(self):
        class Holder:
            def __init__(self):
                self.recurrent_state = torch.zeros(2, 2, dtype=torch.bfloat16)
                self.ssm_state = [torch.zeros(2, dtype=torch.float16)]
                self.other = torch.zeros(2, dtype=torch.bfloat16)

        h = Holder()
        self.assertEqual(h.recurrent_state.dtype, torch.bfloat16)
        with self.assertRaises(AssertionError):
            fp32_state.assert_recurrent_fp32(h, "test")
        n = fp32_state.cast_recurrent_to_fp32(h)
        self.assertGreaterEqual(n, 2)
        self.assertEqual(h.recurrent_state.dtype, torch.float32)
        self.assertEqual(h.other.dtype, torch.bfloat16)  # non-state untouched
        dtypes = fp32_state.assert_recurrent_fp32(h, "test")
        self.assertTrue(all(v == "torch.float32" for v in dtypes.values()))
        d = {"recurrent_states": torch.zeros(2, dtype=torch.float16)}
        fp32_state.cast_recurrent_to_fp32(d)
        self.assertEqual(d["recurrent_states"].dtype, torch.float32)

    def test_patch_hf_gdn_fp32(self):
        class Mod(nn.Module):
            def __init__(self):
                super().__init__()
                self.recurrent_state = torch.zeros(2, dtype=torch.float16)
                self.config = type("C", (), {"mamba_ssm_dtype": "bfloat16"})()
                self.lin = nn.Linear(2, 2)

            def forward(self, x):
                self.recurrent_state = self.recurrent_state + 0.0
                return self.lin(x)

        m = Mod()
        info = fp32_state.patch_hf_gdn_fp32(m)
        self.assertEqual(m.config.mamba_ssm_dtype, "float32")
        self.assertEqual(m.recurrent_state.dtype, torch.float32)
        m(torch.randn(1, 2))
        self.assertEqual(m.recurrent_state.dtype, torch.float32)
        self.assertGreaterEqual(info["hooked"], 1)


class TestUseReentrantFalse(unittest.TestCase):
    def test_frozen_embed_checkpoint_grads(self):
        import torch.utils.checkpoint as cp

        torch.manual_seed(3)

        class Tiny(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(16, 8)
                self.emb.weight.requires_grad_(False)
                self.lin = nn.Linear(8, 8)

            def block(self, x):
                return torch.tanh(self.lin(x))

        for use_reentrant in (False, True):
            m = Tiny()
            ids = torch.randint(0, 16, (2, 4))
            x = m.emb(ids)
            y = cp.checkpoint(m.block, x, use_reentrant=use_reentrant)
            if use_reentrant:
                # reentrant checkpoint either raises or leaves zero grads with frozen inputs
                try:
                    y.sum().backward()
                except RuntimeError:
                    pass
                g = m.lin.weight.grad
                self.assertTrue(
                    g is None or float(g.abs().sum()) == 0.0,
                    "expected reentrant checkpoint to zero grads on frozen inputs",
                )
            else:
                y.sum().backward()
                g = m.lin.weight.grad
                self.assertIsNotNone(g)
                self.assertGreater(
                    float(g.abs().sum()), 0.0, "use_reentrant=False must propagate gradients"
                )


class TestExportFold(unittest.TestCase):
    def test_export_patched_model_folds_and_patches(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td, "src")
            out = Path(td, "out")
            src.mkdir()
            base = "model.language_model.layers.0.mlp.up_proj"
            suh = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float16)
            svh = torch.ones(2, dtype=torch.float16)
            save_file(
                {
                    base + ".suh": suh,
                    base + ".svh": svh,
                    base + ".trellis": torch.zeros(4, dtype=torch.uint16),
                    "model.language_model.layers.0.input_layernorm.weight": torch.zeros(
                        4, dtype=torch.float16
                    ),
                },
                str(src / "model.safetensors"),
            )

            class FakeMod:
                def __init__(self):
                    self.svh = torch.nn.Parameter(torch.tensor([1.5, 0.5]))
                    self.suh_mult = torch.nn.Parameter(torch.tensor([2.0, 1.0, 0.5, 2.0]))

            class FakeNorm:
                def __init__(self):
                    self.weight = torch.nn.Parameter(torch.tensor([0.1, 0.2, 0.3, 0.4]))

            mods = {base: FakeMod()}
            norms = {"model.language_model.layers.0.input_layernorm.weight": FakeNorm()}
            n = export_stock.export_patched_model(src, out, mods, norms)
            self.assertEqual(n, 3)
            d = load_file(str(out / "model.safetensors"))
            self.assertTrue(
                torch.allclose(d[base + ".svh"], torch.tensor([1.5, 0.5], dtype=torch.float16))
            )
            self.assertTrue(
                torch.allclose(
                    d[base + ".suh"], torch.tensor([2.0, 2.0, 1.5, 8.0], dtype=torch.float16)
                )
            )
            self.assertTrue(
                torch.allclose(
                    d["model.language_model.layers.0.input_layernorm.weight"],
                    torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float16),
                )
            )
            # no custom/shadow tensors written
            self.assertEqual(
                set(d.keys()),
                {
                    base + ".suh",
                    base + ".svh",
                    base + ".trellis",
                    "model.language_model.layers.0.input_layernorm.weight",
                },
            )
            # refuses to overwrite an existing out dir
            with self.assertRaises(FileExistsError):
                export_stock.export_patched_model(src, out, mods, norms)

    def test_accounting_groups(self):
        with tempfile.TemporaryDirectory() as td:
            base = "model.language_model.layers.0.mlp.up_proj"
            save_file(
                {
                    base + ".suh": torch.zeros(8, dtype=torch.float16),
                    base + ".svh": torch.zeros(12, dtype=torch.float16),
                    base + ".trellis": torch.zeros(6, dtype=torch.uint16),
                    "lm_head.suh": torch.zeros(8, dtype=torch.float16),
                    "lm_head.svh": torch.zeros(16, dtype=torch.float16),
                    "lm_head.trellis": torch.zeros(6, dtype=torch.uint16),
                    "model.language_model.embed_tokens.weight": torch.zeros(
                        16, 8, dtype=torch.float16
                    ),
                    "mtp.fc.suh": torch.zeros(8, dtype=torch.float16),
                    "mtp.fc.svh": torch.zeros(4, dtype=torch.float16),
                    "mtp.fc.trellis": torch.zeros(6, dtype=torch.uint16),
                },
                str(Path(td) / "model.safetensors"),
            )
            a = export_stock.analyze_exl3(td)
            self.assertEqual(a["params_by_group"]["text_trunk"], 8 * 12)
            self.assertEqual(a["params_by_group"]["lm_head"], 8 * 16)
            self.assertEqual(a["params_by_group"]["embed"], 16 * 8)
            self.assertEqual(a["params_by_group"]["mtp"], 8 * 4)
            # resident excludes host embed
            b = a["bytes_by_group"]
            self.assertLess(
                b["text_trunk"] + b["lm_head"], b["text_trunk"] + b["embed"] + b["lm_head"]
            )


class TestExportNgramSidecar(unittest.TestCase):
    def test_qwen4_ngram_sidecar_excluded_and_stock_keys(self):
        with tempfile.TemporaryDirectory() as td:
            base = "model.language_model.layers.0.mlp.shared_expert.up_proj"
            ng = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
            save_file(
                {
                    base + ".suh": torch.zeros(8, dtype=torch.float16),
                    base + ".svh": torch.zeros(12, dtype=torch.float16),
                    base + ".trellis": torch.zeros(6, dtype=torch.uint16),
                    "lm_head.suh": torch.zeros(8, dtype=torch.float16),
                    "lm_head.svh": torch.zeros(16, dtype=torch.float16),
                    "lm_head.trellis": torch.zeros(6, dtype=torch.uint16),
                    "model.language_model.embed_tokens.weight": torch.zeros(
                        16, 8, dtype=torch.float16
                    ),
                    # PLE Layer-2 n-gram sidecar: must count separately, 0 B resident.
                    ng + ".shard_0.trellis": torch.zeros(100, 4, dtype=torch.int16),
                    ng + ".head_bias": torch.zeros(2, 8, dtype=torch.float16),
                    ng + ".head_offsets": torch.zeros(2, dtype=torch.int64),
                    ng + ".head_vocab_sizes": torch.zeros(2, dtype=torch.int64),
                    ng + ".layer_multipliers": torch.zeros(3, dtype=torch.int64),
                },
                str(Path(td) / "model.safetensors"),
            )
            a = export_stock.analyze_exl3(td)
            self.assertEqual(
                a["bytes_by_group"]["ngram_sidecar"],
                100 * 4 * 2 + 2 * 8 * 2 + 2 * 8 + 2 * 8 + 3 * 8,
            )
            self.assertEqual(a["bytes_by_group"]["text_trunk"], (8 + 12) * 2 + 6 * 2)
            self.assertEqual(
                a["resident_gb_excl_mtp_host_embed"],
                round(((8 + 12) * 2 + 6 * 2 + (8 + 16) * 2 + 6 * 2) / 1e9, 4),
            )
            self.assertGreater(a["bytes_by_group"]["ngram_sidecar"], 0)
            self.assertEqual(
                a["ngram_sidecar_gb_excluded"], 0.0
            )  # tiny synthetic file rounds to 0 GB
            self.assertAlmostEqual(
                a["all_files_gb_incl_ngram_sidecar"],
                a["text_file_gb_incl_vision"] + a["ngram_sidecar_gb_excluded"],
                places=4,
            )
            for k in (
                ng + ".shard_0.trellis",
                ng + ".head_bias",
                ng + ".head_offsets",
                ng + ".head_vocab_sizes",
                ng + ".layer_multipliers",
                "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets",
                "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
            ):
                self.assertTrue(export_stock.is_stock_tensor_key(k), k)
            self.assertFalse(export_stock.is_stock_tensor_key("foo.custom_tensor"))
            self.assertFalse(export_stock.is_stock_tensor_key("foo.recurrent_state"))


class TestOnQCLIDefaults(unittest.TestCase):
    def test_preexisting_export_dir_preserved_before_training(self):
        import tempfile
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "existing_out"
            out.mkdir()
            (out / "keep.txt").write_text("pre-existing user data")
            work = Path(td) / "work"
            args = SimpleNamespace(
                work_dir=str(work),
                out_dir=str(out),
                export=True,
                seed=1234,
                calib_train="missing",
                calib_eval="missing",
                rollout_targets=None,
            )
            with self.assertRaises(FileExistsError):
                ot.run_recovery(args)
            self.assertTrue(out.is_dir())
            self.assertEqual((out / "keep.txt").read_text(), "pre-existing user data")

    def test_gate_defaults_come_from_prior(self):
        from unittest import mock

        captured = {}

        def fake_run(args):
            captured["args"] = args
            return {"exported": False}

        with mock.patch.object(ot, "run_recovery", side_effect=fake_run):
            rc = ot.main(
                [
                    "--hf-dir",
                    "x",
                    "--exl3-dir",
                    "y",
                    "--work-dir",
                    "z",
                    "--calib-train",
                    "a",
                    "--calib-eval",
                    "b",
                    "--rollout-targets",
                    "c",
                    "--no-export",
                ]
            )
        self.assertEqual(rc, 0)
        a = captured["args"]
        self.assertAlmostEqual(a.domain_regression_tol, 0.02)
        self.assertFalse(a.require_all_domains_drop)
        self.assertAlmostEqual(a.p99_9_tol, 0.02)
        self.assertTrue(a.require_top1_nonregress)


class TestEvalSpeed(unittest.TestCase):
    def test_eval_speed_no_stop_conditions_actual_tokens_and_prefill_split(self):
        import sys
        import types
        from unittest import mock

        from hybrid_ptq.core import eval_suite

        calls = []

        class FakeGen:
            def generate(self, **kw):
                calls.append(kw)
                n = 1 if kw["max_new_tokens"] == 1 else int(kw["max_new_tokens"])
                return "", {"new_tokens": n, "prompt_tokens": 100}

        class FakeTok:
            eos_token_id = 0

            def encode(self, text, encode_special_tokens=True):
                return torch.zeros((1, 100), dtype=torch.long)

        fake_exl3 = types.ModuleType("exllamav3")
        fake_gen = types.ModuleType("exllamav3.generator")
        fake_sampler = types.ModuleType("exllamav3.generator.sampler")
        fake_sampler.ArgmaxSampler = lambda: object()
        fake_exl3.generator = fake_gen
        fake_gen.sampler = fake_sampler
        old = {
            k: sys.modules.get(k)
            for k in ("exllamav3", "exllamav3.generator", "exllamav3.generator.sampler")
        }
        sys.modules["exllamav3"] = fake_exl3
        sys.modules["exllamav3.generator"] = fake_gen
        sys.modules["exllamav3.generator.sampler"] = fake_sampler
        try:
            with (
                mock.patch.object(eval_suite, "render_chat", lambda tok, p, **_kw: p),
                mock.patch.object(eval_suite.time, "time", side_effect=[0.0, 1.0, 2.0, 7.0]),
            ):
                res = eval_suite.eval_speed(
                    FakeGen(), FakeTok(), prompt_tokens=400, gen_tokens=512, kv_bits=8
                )
        finally:
            for k, v in old.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v
        # warmup, prefill, full generation; no EOS stop conditions may truncate decode
        self.assertEqual([c["max_new_tokens"] for c in calls], [8, 1, 512])
        self.assertTrue(all(c["stop_conditions"] == [] for c in calls))
        # all three passes use distinct prompts to prevent prefix-cache hits
        prompts = [c["prompt"] for c in calls]
        self.assertEqual(len(set(prompts)), 3)
        self.assertTrue(prompts[0].startswith("Warmup."))
        self.assertTrue(prompts[1].startswith("A: "))
        self.assertTrue(prompts[2].startswith("B: "))
        # prefill=1s, total=5s -> decode=4s; (512-1) decode tokens / 4s = 127.75 tok/s
        self.assertEqual(res["speed_gen_tokens"], 512)
        self.assertEqual(res["speed_decode_tokens"], 511)
        self.assertEqual(res["speed_prefill_sec"], 1.0)
        self.assertEqual(res["speed_decode_sec"], 4.0)
        self.assertAlmostEqual(res["speed_tok_s"], 127.75, places=2)
        self.assertEqual(res["speed_prefill_tok_s"], 100.0)


class TestEvalCap50(unittest.TestCase):
    def test_cap50_records_untruncated_out_chars_and_out_tokens(self):
        import json
        import sys
        import tempfile
        import types
        from unittest import mock

        from hybrid_ptq.core import eval_suite

        answer = "step " * 250 + "#### 42"
        self.assertGreater(len(answer), 200)

        class FakeGen:
            def generate(self, **kw):
                return answer, {"new_tokens": 321}

        class FakeTok:
            eos_token_id = None

        fake_exl3 = types.ModuleType("exllamav3")
        fake_gen = types.ModuleType("exllamav3.generator")
        fake_sampler = types.ModuleType("exllamav3.generator.sampler")
        fake_sampler.ArgmaxSampler = lambda: object()
        fake_exl3.generator = fake_gen
        fake_gen.sampler = fake_sampler
        old = {
            k: sys.modules.get(k)
            for k in ("exllamav3", "exllamav3.generator", "exllamav3.generator.sampler")
        }
        sys.modules["exllamav3"] = fake_exl3
        sys.modules["exllamav3.generator"] = fake_gen
        sys.modules["exllamav3.generator.sampler"] = fake_sampler
        try:
            with tempfile.TemporaryDirectory() as td:
                cap = Path(td) / "cap.json"
                cap.write_text(
                    json.dumps(
                        {
                            "items": [
                                {"id": "gsm8k_00", "kind": "gsm8k", "prompt": "q", "expected": "42"}
                            ]
                        }
                    )
                )
                with mock.patch.object(eval_suite, "render_chat", lambda tok, p, **_kw: p):
                    res = eval_suite.eval_cap50(FakeGen(), FakeTok(), cap)
        finally:
            for k, v in old.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v
        d = res["cap50_details"][0]
        self.assertTrue(d["ok"])
        self.assertEqual(d["out_chars"], len(answer))
        self.assertEqual(d["out_tokens"], 321)
        self.assertGreater(d["out_chars"], 200)
        self.assertEqual(len(d["got"]), 200)  # preview is only for logs


if __name__ == "__main__":
    unittest.main()
