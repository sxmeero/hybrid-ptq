"""CPU unit tests for Batch 4 OnQ-Scale v2 trainer integration (clean loss, B9, PLE history, L2)."""

from __future__ import annotations

import math
import unittest

import torch

from hybrid_ptq.core import onq_trainer as ot
from hybrid_ptq.core import qwen4_onq as q4


class _DummyNG:
    def __init__(self):
        self.last_hist = None

    def forward(self, hist, _params):
        self.last_hist = hist.clone()
        return torch.zeros((hist.shape[0], hist.shape[1] - 2, 8), dtype=torch.float32)


class TestOnQV2CleanLossAndNormalization(unittest.TestCase):
    def test_no_1e9_distortion_on_small_pu(self):
        # Peaked teacher distribution on V=2000 where true tail ~= 1e-6 -> p_u ~= 5e-10 < 1e-9.
        # Clean dynamic_kl_from_logits must not clamp p_u upward to 1e-9 and must obey KL >= 0.
        torch.manual_seed(11)
        v = 2048
        k_t = 4
        t_logits = torch.full((3, v), -22.0)
        t_logits[:, :k_t] = torch.randn(3, k_t)
        t_logits[:, 2000:] = float("-inf")
        t_lp = torch.log_softmax(t_logits.double(), dim=-1)
        top_lp, top_i = torch.topk(t_lp, k=k_t, dim=-1)
        tail = (1.0 - top_lp.exp().sum(dim=-1)).clamp_min(0.0).float()
        self.assertLess(float((tail / float(2000 - k_t)).max().item()), 1e-9)
        s_logits = torch.randn(3, v)
        rl, kl, _m = ot.dynamic_kl_from_logits(
            s_logits, top_i, top_lp.float(), tail, student_topk=16, valid_vocab=2000
        )
        self.assertTrue(torch.isfinite(rl).all().item())
        self.assertTrue(torch.isfinite(kl).all().item())
        self.assertTrue(torch.all(rl >= -1e-6).item())
        self.assertTrue(torch.all(kl >= -1e-6).item())

        # Exact self-match with zero tail must yield exact 0.0 (no 1e-9 residual artifact).
        logits_small = torch.randn(2, 16)
        lp_all = torch.log_softmax(logits_small, dim=-1)
        top_lp_all, top_i_all = torch.topk(lp_all, k=16, dim=-1)
        rl0, kl0, _m0 = ot.dynamic_kl_from_logits(
            logits_small, top_i_all, top_lp_all, torch.zeros(2), student_topk=4
        )
        self.assertTrue(torch.allclose(rl0, torch.zeros_like(rl0), atol=1e-6))
        self.assertTrue(torch.allclose(kl0, torch.zeros_like(kl0), atol=1e-6))

    def test_total_masked_tokens_normalization_matches_single_pass(self):
        torch.manual_seed(42)
        t, h, v = 6, 8, 24
        w = torch.randn(h, v)
        layer = ot.DenseUnitLayer(w)
        svh1 = torch.ones(v, requires_grad=True)
        svh2 = torch.ones(v, requires_grad=True)
        hidden = torch.randn(t, h)
        logits_ref = hidden @ w
        lp = torch.log_softmax(logits_ref, dim=-1)
        top_lp, top_i = torch.topk(lp, k=4, dim=-1)
        tail = (1.0 - top_lp.exp().sum(dim=-1)).clamp_min(0.0)
        gm = torch.tensor([True, False, True, True, False, True])  # 4 masked tokens: 2 + 2

        h1 = hidden.clone().requires_grad_(True)
        loss_full = ot.chunked_lm_head_dynamic_kl(
            h1, layer, svh1, top_i, top_lp, tail, gm, chunk_size=3, student_topk=4
        )
        loss_full.backward()

        # Two separate chunks normalized by total_masked_tokens=4 must sum to identical grads!
        h2a = hidden[:3].clone().requires_grad_(True)
        h2b = hidden[3:].clone().requires_grad_(True)
        la = ot.chunked_lm_head_dynamic_kl(
            h2a,
            layer,
            svh2,
            top_i[:3],
            top_lp[:3],
            tail[:3],
            gm[:3],
            chunk_size=3,
            student_topk=4,
            total_masked_tokens=4,
        )
        lb = ot.chunked_lm_head_dynamic_kl(
            h2b,
            layer,
            svh2,
            top_i[3:],
            top_lp[3:],
            tail[3:],
            gm[3:],
            chunk_size=3,
            student_topk=4,
            total_masked_tokens=4,
        )
        (la + lb).backward()
        self.assertTrue(torch.allclose(svh1.grad, svh2.grad, atol=1e-5))
        self.assertTrue(torch.allclose(h1.grad[:3], h2a.grad, atol=1e-5))
        self.assertTrue(torch.allclose(h1.grad[3:], h2b.grad, atol=1e-5))

    def test_filter_nonzero_mask_segments_and_dense_anchor_l2(self):
        s_ok = {"input_ids": torch.arange(10), "gen_mask": torch.tensor([False] * 4 + [True] * 6)}
        s_zero = {"input_ids": torch.arange(10), "gen_mask": torch.tensor([False] * 8 + [True] * 2)}
        kept = ot.filter_nonzero_mask_segments([s_ok, s_zero], seq_cap=6)
        self.assertEqual(len(kept), 1)
        with self.assertRaises(ValueError):
            ot.filter_nonzero_mask_segments([s_zero], seq_cap=6)

        p = torch.nn.Parameter(torch.tensor([2.0, 3.0]))
        p.grad = torch.tensor([0.1, -0.2])
        a0 = torch.tensor([1.0, 1.0])
        ot.apply_dense_anchor_l2([p], [a0], anchor_l2=0.5)
        self.assertTrue(torch.allclose(p.grad, torch.tensor([0.1 + 0.5 * 1.0, -0.2 + 0.5 * 2.0])))


class TestQwen4PlePrefixAndChunkPlan(unittest.TestCase):
    def test_ngram_embedding_uses_real_prefix_history_not_eos(self):
        ng = _DummyNG()
        mod = q4.Qwen4NgramEmbeddingEXL3(
            ng,
            context_len=2,
            eos_token_id=q4.NGRAM_EOS,
            heads_per_ngram=8,
            ngram_size=3,
            ple_embed_dim=8,
        )
        ids = torch.tensor([[10, 11, 12, 13, 14, 15, 16, 17]], dtype=torch.long)
        plan = q4.plan_qwen4_tbptt_chunks(
            ids, chunk_len=4, prefix_no_grad_len=4, ple_context_len=2, eos_token_id=q4.NGRAM_EOS
        )
        self.assertEqual(len(plan), 2)
        # Chunk 0 starts with EOS; chunk 1 starts with REAL tokens [12, 13], never NGRAM_EOS.
        self.assertEqual(plan[0]["ple_prefix_ids"][0].tolist(), [q4.NGRAM_EOS, q4.NGRAM_EOS])
        self.assertEqual(plan[1]["ple_prefix_ids"][0].tolist(), [12, 13])

        mod.set_prefix_ids(plan[1]["ple_prefix_ids"])
        out = mod(ids[:, 4:8])
        self.assertEqual(tuple(out.shape), (1, 4, 8))
        self.assertEqual(ng.last_hist[0].tolist(), [12, 13, 14, 15, 16, 17])
        self.assertNotIn(q4.NGRAM_EOS, ng.last_hist[0].tolist())

        # Misaligned chunk_len (not % 4) must fail loudly for QSA 4:1 compressor.
        with self.assertRaises(ValueError):
            q4.plan_qwen4_tbptt_chunks(ids, chunk_len=3, prefix_no_grad_len=0)
        self.assertTrue(math.isfinite(float(out.sum().item())))


if __name__ == "__main__":
    unittest.main()
