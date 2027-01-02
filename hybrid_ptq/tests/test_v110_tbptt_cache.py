"""CPU unit tests for v1.1.0 warm-state chunked TBPTT boundary cache (Goal 3 / Batch 4)."""

from __future__ import annotations

import types
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from hybrid_ptq.core.tbptt_cache import (
    BoundarySnapshot,
    SnapshotHybridCache,
    extract_ple_history,
    phase_schedule_for_step,
    plan_tbptt_chunks,
    snapshot_from_hf_cache,
)


class _SyntheticLinearAndPleLayer(nn.Module):
    """Layer 0: GDN-like FP32 recurrent state + conv1d + Layer-2 PLE conv1d."""

    def __init__(self, dim: int, state_dim: int, conv_k: int = 4) -> None:
        super().__init__()
        self.dim = dim
        self.state_dim = state_dim
        self.conv_k = conv_k
        self.proj_in = nn.Linear(dim, dim, bias=False)
        self.proj_k = nn.Linear(dim, state_dim, bias=False)
        self.proj_v = nn.Linear(dim, state_dim, bias=False)
        self.proj_out = nn.Linear(state_dim, dim, bias=False)
        self.conv_weight = nn.Parameter(torch.randn(dim, 1, conv_k) * 0.2)
        self.ple_conv_weight = nn.Parameter(torch.randn(dim, 1, conv_k) * 0.2)
        self.decay = nn.Parameter(torch.tensor(0.85))

    def forward(
        self, x: torch.Tensor, cache: SnapshotHybridCache
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Intentionally request fresh clones from snapshot; simulate an in-place op on the clone.
        s = cache.get_recurrent_state(0, device=x.device)
        if s is None:
            s = torch.zeros((x.shape[0], self.state_dim, self.state_dim), dtype=torch.float32)
        else:
            # Verify clone isolation: in-place mutation must NOT corrupt snapshot.
            s.mul_(1.0)

        conv_state = cache.get_conv_state(0, device=x.device)
        if conv_state is None:
            conv_state = torch.zeros((x.shape[0], self.dim, self.conv_k - 1), dtype=x.dtype)
        ple_state = cache.get_ple_conv_state(device=x.device)
        if ple_state is None:
            ple_state = torch.zeros((x.shape[0], self.dim, self.conv_k - 1), dtype=x.dtype)

        h = self.proj_in(x)
        h_ch = h.transpose(1, 2)
        conv_in = torch.cat([conv_state, h_ch], dim=-1)
        conv_out = F.conv1d(conv_in, self.conv_weight, groups=self.dim).transpose(1, 2)

        ple_in = torch.cat([ple_state, h_ch], dim=-1)
        ple_out = F.conv1d(ple_in, self.ple_conv_weight, groups=self.dim).transpose(1, 2)

        # Tiny recurrent scan in FP32.
        k = self.proj_k(conv_out).float()
        v = self.proj_v(ple_out).float()
        decay = torch.sigmoid(self.decay).float()
        outs = []
        for t in range(x.shape[1]):
            kv = torch.einsum("bi,bj->bij", k[:, t], v[:, t])
            s = s * decay + kv
            y_t = torch.einsum("bij,bi->bj", s, k[:, t])
            outs.append(y_t)
        y = torch.stack(outs, dim=1).to(dtype=x.dtype)
        out = x + self.proj_out(y) + 0.1 * conv_out + 0.1 * ple_out
        next_conv = conv_in[..., -(self.conv_k - 1) :]
        next_ple = ple_in[..., -(self.conv_k - 1) :]
        return out, s, next_conv, next_ple


class _SyntheticAttnAndQsaLayer(nn.Module):
    """Layer 1: Causal-style attention with KV cache + QSA 4:1 indexer keys."""

    def __init__(self, dim: int, n_heads: int, head_dim: int, compress_ratio: int = 4) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.compress_ratio = compress_ratio
        self.q_proj = nn.Linear(dim, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(dim, n_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(dim, n_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, dim, bias=False)
        self.idx_proj = nn.Linear(dim, head_dim, bias=False)

    def forward(
        self, x: torch.Tensor, cache: SnapshotHybridCache
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        # Functional KV concat against detached snapshot (never mutates snapshot).
        full_k, full_v = cache.update(k, v, layer_idx=1)

        # QSA 4:1 compressed indexer keys.
        pooled = x.view(bsz, seq_len // self.compress_ratio, self.compress_ratio, -1).mean(dim=2)
        new_idx_k = self.idx_proj(pooled)
        full_idx_k = cache.update_indexer_keys(new_idx_k, layer_idx=1)

        scale = self.head_dim**-0.5
        scores = torch.matmul(q, full_k.transpose(-2, -1)) * scale
        pos = cache.get_cache_position(seq_len=seq_len, device=x.device)
        k_pos = torch.arange(full_k.shape[-2], device=x.device)
        causal_mask = k_pos.unsqueeze(0) > pos.unsqueeze(1)
        scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), -1e4)
        attn = F.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, full_v).transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        idx_bonus = full_idx_k.mean(dim=1, keepdim=True).repeat(1, seq_len, self.n_heads)
        out = x + self.o_proj(ctx + 0.05 * idx_bonus)
        return out, full_k, full_v, full_idx_k


class _SyntheticHybridModel(nn.Module):
    def __init__(self, dim: int = 8, state_dim: int = 4, n_heads: int = 2, head_dim: int = 4):
        super().__init__()
        self.layer0 = _SyntheticLinearAndPleLayer(dim, state_dim)
        self.layer1 = _SyntheticAttnAndQsaLayer(dim, n_heads, head_dim)

    def forward(self, x: torch.Tensor, cache: SnapshotHybridCache, use_ckpt: bool) -> torch.Tensor:
        if use_ckpt:
            h, _s, _c, _p = checkpoint(self.layer0, x, cache, use_reentrant=False)
            out, _fk, _fv, _fi = checkpoint(self.layer1, h, cache, use_reentrant=False)
        else:
            h, _s, _c, _p = self.layer0(x, cache)
            out, _fk, _fv, _fi = self.layer1(h, cache)
        return out


class TestV110TbpttCache(unittest.TestCase):
    def _make_snapshot(self, batch: int = 2, past_len: int = 8) -> BoundarySnapshot:
        torch.manual_seed(42)
        return BoundarySnapshot(
            recurrent_states={0: torch.randn(batch, 4, 4, dtype=torch.bfloat16)},
            conv_states={0: torch.randn(batch, 8, 3, dtype=torch.float32)},
            ple_conv_state=torch.randn(batch, 8, 3, dtype=torch.float32),
            key_cache={1: torch.randn(batch, 2, past_len, 4, dtype=torch.float32)},
            value_cache={1: torch.randn(batch, 2, past_len, 4, dtype=torch.float32)},
            indexer_key_cache={1: torch.randn(batch, past_len // 4, 4, dtype=torch.float32)},
            ple_ngram_prefix_ids=torch.tensor([[11, 12], [21, 22]], dtype=torch.int64),
            past_len=past_len,
            indexer_compress_ratio=4,
        )

    def test_checkpoint_recompute_invariance_and_snapshot_immutability(self) -> None:
        torch.manual_seed(7)
        ref_model = _SyntheticHybridModel()
        ckpt_model = _SyntheticHybridModel()
        ckpt_model.load_state_dict(ref_model.state_dict())

        x = torch.randn(2, 8, 8, dtype=torch.float32, requires_grad=True)
        x_ckpt = x.detach().clone().requires_grad_(True)
        snap = self._make_snapshot(batch=2, past_len=8)
        cache_ref = SnapshotHybridCache(snap, chunk_len=8)
        cache_ckpt = SnapshotHybridCache(snap.clone_detached(), chunk_len=8)

        out_ref = ref_model(x, cache_ref, use_ckpt=False)
        loss_ref = (out_ref**2).mean()
        loss_ref.backward()

        out_ckpt = ckpt_model(x_ckpt, cache_ckpt, use_ckpt=True)
        loss_ckpt = (out_ckpt**2).mean()
        loss_ckpt.backward()

        self.assertTrue(torch.allclose(out_ref, out_ckpt, atol=1e-6))
        self.assertIsNotNone(x.grad)
        self.assertIsNotNone(x_ckpt.grad)
        self.assertTrue(torch.allclose(x.grad, x_ckpt.grad, atol=1e-6))

        for (n_r, p_r), (n_c, p_c) in zip(
            ref_model.named_parameters(), ckpt_model.named_parameters(), strict=True
        ):
            self.assertEqual(n_r, n_c)
            self.assertIsNotNone(p_r.grad, f"missing ref grad for {n_r}")
            self.assertIsNotNone(p_c.grad, f"missing ckpt grad for {n_c}")
            self.assertTrue(
                torch.allclose(p_r.grad, p_c.grad, atol=1e-6),
                f"grad mismatch for {n_r}",
            )

        self.assertTrue(cache_ref.verify_snapshot_unchanged())
        self.assertTrue(cache_ckpt.verify_snapshot_unchanged())
        self.assertEqual(cache_ckpt.get_seq_length(1), 8)
        cache_ckpt.assert_snapshot_unchanged()

        # Confirm mutating a snapshot tensor triggers verify_snapshot_unchanged()==False and raises.
        snap_mut = snap.clone_detached()
        cache_mut = SnapshotHybridCache(snap_mut, chunk_len=8)
        snap_mut.recurrent_states[0].zero_()
        self.assertFalse(cache_mut.verify_snapshot_unchanged())
        with self.assertRaises(RuntimeError):
            cache_mut.assert_snapshot_unchanged()

    def test_five_state_carry_over_and_next_snapshot(self) -> None:
        torch.manual_seed(13)
        snap = self._make_snapshot(batch=2, past_len=8)
        cache = SnapshotHybridCache(snap, chunk_len=4)
        self.assertEqual(cache.get_cache_position().tolist(), [8, 9, 10, 11])
        self.assertEqual(
            cache.get_ple_ngram_prefix_ids(batch_size=2).tolist(), [[11, 12], [21, 22]]
        )

        # Record end-of-chunk outputs (BF16 recurrent input must upcast to FP32).
        new_rec = torch.randn(2, 4, 4, dtype=torch.bfloat16)
        new_conv = torch.randn(2, 8, 3, dtype=torch.float32)
        new_ple = torch.randn(2, 8, 3, dtype=torch.float32)
        new_k = torch.randn(2, 2, 12, 4, dtype=torch.float32)
        new_v = torch.randn(2, 2, 12, 4, dtype=torch.float32)
        new_idx_k = torch.randn(2, 3, 4, dtype=torch.float32)
        cache.record_chunk_outputs(
            recurrent_states={0: new_rec},
            conv_states={0: new_conv},
            ple_conv_state=new_ple,
            key_cache={1: new_k},
            value_cache={1: new_v},
            indexer_key_cache={1: new_idx_k},
            trailing_input_ids=torch.tensor([[101, 102, 103, 104], [201, 202, 203, 204]]),
            ple_context_len=2,
            chunk_len=4,
        )
        nxt = cache.to_next_snapshot()
        self.assertEqual(nxt.past_len, 12)
        self.assertEqual(nxt.recurrent_states[0].dtype, torch.float32)
        self.assertTrue(torch.allclose(nxt.recurrent_states[0], new_rec.float()))
        self.assertTrue(torch.equal(nxt.conv_states[0], new_conv))
        self.assertTrue(torch.equal(nxt.ple_conv_state, new_ple))
        self.assertTrue(torch.equal(nxt.key_cache[1], new_k))
        self.assertTrue(torch.equal(nxt.value_cache[1], new_v))
        self.assertTrue(torch.equal(nxt.indexer_key_cache[1], new_idx_k))
        self.assertEqual(nxt.ple_ngram_prefix_ids.tolist(), [[103, 104], [203, 204]])
        self.assertEqual(nxt.ple_ngram_prefix_ids.dtype, torch.int64)
        self.assertEqual(nxt.ple_ngram_prefix_ids.device.type, "cpu")
        self.assertTrue(cache.verify_snapshot_unchanged())

        # Caller mutating recorded source tensors must not affect next snapshot.
        new_rec.zero_()
        new_conv.zero_()
        self.assertFalse(torch.all(nxt.recurrent_states[0] == 0))
        self.assertFalse(torch.all(nxt.conv_states[0] == 0))

    def test_snapshot_from_hf_cache_v4_v5_and_fp32_guards(self) -> None:
        torch.manual_seed(21)
        rec_bf16 = torch.randn(1, 4, 4, dtype=torch.bfloat16)
        rec_fp16 = torch.randn(1, 4, 4, dtype=torch.float16)
        conv_t = torch.randn(1, 8, 3, dtype=torch.float32)
        ple_t = torch.randn(1, 8, 3, dtype=torch.float32)
        k_t = torch.randn(1, 2, 8, 4, dtype=torch.float32)
        v_t = torch.randn(1, 2, 8, 4, dtype=torch.float32)
        idx_t = torch.randn(1, 2, 4, dtype=torch.float32)

        # Transformers 4.x-style key_cache / value_cache cache.
        hf_v4 = types.SimpleNamespace(
            key_cache=[None, k_t],
            value_cache=[None, v_t],
            recurrent_states={0: rec_bf16},
            conv_states={0: conv_t},
            ple_conv_state=ple_t,
            indexer_key_cache={1: idx_t},
            get_seq_length=lambda: 8,
        )
        s4 = snapshot_from_hf_cache(hf_v4, trailing_input_ids=torch.tensor([5, 6, 7, 8]))
        self.assertEqual(s4.past_len, 8)
        self.assertEqual(s4.recurrent_states[0].dtype, torch.float32)
        self.assertTrue(torch.equal(s4.conv_states[0], conv_t))
        self.assertTrue(torch.equal(s4.ple_conv_state, ple_t))
        self.assertTrue(torch.equal(s4.key_cache[1], k_t))
        self.assertTrue(torch.equal(s4.value_cache[1], v_t))
        self.assertTrue(torch.equal(s4.indexer_key_cache[1], idx_t))
        self.assertEqual(s4.ple_ngram_prefix_ids.tolist(), [[7, 8]])

        # Transformers 5.x-style cache.layers[i].keys / .values / .recurrent_state / .conv_state.
        hf_v5 = types.SimpleNamespace(
            layers=[
                types.SimpleNamespace(recurrent_state=rec_fp16, conv_state=conv_t),
                types.SimpleNamespace(keys=k_t, values=v_t, indexer_keys=idx_t),
            ],
            ple_conv_state=ple_t,
            get_seq_length=lambda: 8,
        )
        s5 = snapshot_from_hf_cache(
            hf_v5, trailing_input_ids=torch.tensor([[10, 20, 30, 40]]), ple_context_len=2
        )
        self.assertEqual(s5.past_len, 8)
        self.assertEqual(s5.recurrent_states[0].dtype, torch.float32)
        self.assertTrue(torch.equal(s5.conv_states[0], conv_t))
        self.assertTrue(torch.equal(s5.key_cache[1], k_t))
        self.assertTrue(torch.equal(s5.value_cache[1], v_t))
        self.assertTrue(torch.equal(s5.indexer_key_cache[1], idx_t))
        self.assertEqual(s5.ple_ngram_prefix_ids.tolist(), [[30, 40]])

        # Plain dict cache also works.
        dict_cache = {
            "key_cache": {1: k_t},
            "value_cache": {1: v_t},
            "ssm_states": {0: rec_bf16},
            "conv_states": {0: conv_t},
            "past_len": 8,
        }
        sd = snapshot_from_hf_cache(dict_cache, ple_conv_state=ple_t, indexer_key_cache={1: idx_t})
        self.assertEqual(sd.recurrent_states[0].dtype, torch.float32)
        self.assertTrue(torch.equal(sd.ple_conv_state, ple_t))
        self.assertTrue(torch.equal(sd.indexer_key_cache[1], idx_t))

        # NaN / Inf recurrent states must be rejected loudly.
        bad_nan = rec_bf16.float().clone()
        bad_nan[0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            snapshot_from_hf_cache({"recurrent_states": {0: bad_nan}})

        bad_inf = rec_bf16.float().clone()
        bad_inf[0, 0, 0] = float("inf")
        with self.assertRaises(ValueError):
            snapshot_from_hf_cache({"recurrent_states": {0: bad_inf}})

    def test_qsa_alignment_guard(self) -> None:
        snap = self._make_snapshot(batch=2, past_len=8)
        with self.assertRaises(ValueError):
            SnapshotHybridCache(snap, chunk_len=10)
        cache_ok = SnapshotHybridCache(snap, chunk_len=12)
        self.assertEqual(cache_ok.chunk_len, 12)

        bad_past = BoundarySnapshot(past_len=6, indexer_compress_ratio=4)
        with self.assertRaises(ValueError):
            SnapshotHybridCache(bad_past, chunk_len=8)

        # Opting out explicitly permits unaligned chunk length.
        cache_bypass = SnapshotHybridCache(snap, chunk_len=10, enforce_qsa_alignment=False)
        self.assertEqual(cache_bypass.chunk_len, 10)

    def test_extract_ple_history_real_prefix(self) -> None:
        ids = torch.tensor([[10, 11, 12, 13, 14, 15], [20, 21, 22, 23, 24, 25]], dtype=torch.long)
        eos = 248044

        p0 = extract_ple_history(ids, chunk_start=0, context_len=2, eos_token_id=eos)
        self.assertEqual(p0.tolist(), [[eos, eos], [eos, eos]])

        p4 = extract_ple_history(ids, chunk_start=4, context_len=2, eos_token_id=eos)
        self.assertEqual(p4.tolist(), [[12, 13], [22, 23]])
        self.assertFalse((p4 == eos).any().item())

        p1 = extract_ple_history(ids, chunk_start=1, context_len=2, eos_token_id=eos)
        self.assertEqual(p1.tolist(), [[eos, 10], [eos, 20]])

        # 1D convenience input promotes to [1, context_len] CPU int64.
        p1d = extract_ple_history(ids[0], chunk_start=4, context_len=2, eos_token_id=eos)
        self.assertEqual(p1d.tolist(), [[12, 13]])
        self.assertEqual(p1d.dtype, torch.int64)
        self.assertEqual(p1d.device.type, "cpu")

    def test_plan_tbptt_chunks_and_phase_schedule(self) -> None:
        chunks = plan_tbptt_chunks(
            16384,
            chunk_len=4096,
            prefix_no_grad_len=12288,
            device_vram_gb=24.0,
            indexer_compress_ratio=4,
        )
        self.assertEqual(len(chunks), 4)
        self.assertEqual([c["requires_grad"] for c in chunks], [False, False, False, True])
        self.assertEqual([c["cache_position_start"] for c in chunks], [0, 4096, 8192, 12288])
        self.assertEqual([c["start"] for c in chunks], [0, 4096, 8192, 12288])
        self.assertEqual([c["end"] for c in chunks], [4096, 8192, 12288, 16384])
        self.assertEqual([c["length"] for c in chunks], [4096, 4096, 4096, 4096])

        # chunk_len=8192 on 24 GB VRAM fails loudly; seq_len=16384 with chunk_len=4096 succeeds.
        with self.assertRaises(ValueError):
            plan_tbptt_chunks(16384, chunk_len=8192, device_vram_gb=24.0)

        # Misaligned chunk_len / prefix_no_grad_len fails loudly when multi-chunk QSA active.
        with self.assertRaises(ValueError):
            plan_tbptt_chunks(16384, chunk_len=2046, indexer_compress_ratio=4)
        with self.assertRaises(ValueError):
            plan_tbptt_chunks(
                16384, chunk_len=4096, prefix_no_grad_len=4098, indexer_compress_ratio=4
            )

        # Phase A: steps 0..49 -> 2048 single chunk.
        for step in range(50):
            sched = phase_schedule_for_step(step, total_steps=70)
            self.assertEqual(sched["phase"], "A")
            self.assertEqual(sched["seq_len"], 2048)
            self.assertEqual(sched["chunk_len"], 2048)
            self.assertEqual(sched["prefix_no_grad_len"], 0)
            self.assertFalse(sched["is_long_prefix"])

        # Phase B: steps 50..69 -> exact 25% (5/20) 12K->4K long prefix steps.
        b_scheds = [phase_schedule_for_step(step, total_steps=70) for step in range(50, 70)]
        self.assertTrue(all(s["phase"] == "B" for s in b_scheds))
        long_steps = [s for s in b_scheds if s["is_long_prefix"]]
        reg_steps = [s for s in b_scheds if not s["is_long_prefix"]]
        self.assertEqual(len(long_steps), 5)
        self.assertEqual(len(reg_steps), 15)
        for s in long_steps:
            self.assertEqual(s["seq_len"], 16384)
            self.assertEqual(s["prefix_no_grad_len"], 12288)
            self.assertEqual(s["chunk_len"], 4096)
        for s in reg_steps:
            self.assertEqual(s["seq_len"], 8192)
            self.assertEqual(s["prefix_no_grad_len"], 0)
            self.assertEqual(s["chunk_len"], 4096)

    def test_transformers5_layer_views_and_checkpoint_context_manager(self) -> None:
        from hybrid_ptq.core.tbptt_cache import allow_snapshot_cache_with_checkpointing

        class _MockHF5Layer:
            def __init__(self, idx: int, is_gdn: bool):
                self.layer_idx = idx
                if is_gdn:
                    self.recurrent_states = [torch.randn(1, 2, 4, dtype=torch.bfloat16)]
                    self.conv_states = [torch.randn(1, 6, 4)]
                else:
                    self.keys = torch.randn(1, 2, 8, 4)
                    self.values = torch.randn(1, 2, 8, 4)

        class _MockHF5Cache:
            def __init__(self):
                self.layers = [_MockHF5Layer(0, True), _MockHF5Layer(1, False)]

            def get_seq_length(self):
                return 8

        snap = snapshot_from_hf_cache(_MockHF5Cache(), indexer_compress_ratio=4)
        self.assertEqual(snap.recurrent_states[0].dtype, torch.float32)
        self.assertIn(0, snap.conv_states)
        self.assertIn(1, snap.key_cache)

        sc = SnapshotHybridCache(snap, chunk_len=4, enforce_qsa_alignment=True)
        self.assertTrue(sc.has_previous_state(0))
        self.assertFalse(sc.has_previous_state(1))
        self.assertEqual(sc.get_query_offset(1), 8)
        self.assertEqual(sc.get_mask_sizes(4, 1), (12, 0))
        self.assertEqual(len(sc.layers), 2)
        self.assertIsNotNone(sc.layers[0].recurrent_states[0])
        cat_conv = sc.update_conv_state(torch.randn(1, 6, 4), 0, conv_kernel_size=4)
        self.assertEqual(tuple(cat_conv.shape), (1, 6, 8))
        sc.update_recurrent_state(torch.randn(1, 2, 4), 0)
        sc.assert_snapshot_unchanged()

        # Simulate HF GradientCheckpointingLayer stripping past_key_values during training.
        class _FakeGCLayer(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.Linear(4, 4, bias=False)
                self.gradient_checkpointing = True
                self._gradient_checkpointing_func = lambda fn, *a: checkpoint(
                    fn, *a, use_reentrant=False
                )
                self.seen_caches: list[object] = []

            def __call__(self, *args, **kwargs):
                if self.gradient_checkpointing and self.training:
                    kwargs["past_key_values"] = None
                    return self._gradient_checkpointing_func(
                        lambda x: nn.Module.__call__(self, x, **kwargs), *args
                    )
                return super().__call__(*args, **kwargs)

            def forward(self, x, past_key_values=None):
                self.seen_caches.append(past_key_values)
                return self.proj(x)

        layer = _FakeGCLayer()
        layer.train()
        x = torch.randn(1, 4, 4, requires_grad=True)
        # Without context manager, past_key_values is stripped to None.
        _ = layer(x, past_key_values=sc)
        self.assertIsNone(layer.seen_caches[-1])
        # Inside context manager, SnapshotHybridCache is preserved across forward + recompute!
        layer.seen_caches.clear()
        with allow_snapshot_cache_with_checkpointing(layer):
            y = layer(x, past_key_values=sc)
            y.sum().backward()
        self.assertGreaterEqual(len(layer.seen_caches), 2)
        self.assertTrue(all(c is sc for c in layer.seen_caches))
        sc.assert_snapshot_unchanged()
        # Context manager restores original behavior on exit and never preserves mutable dicts.
        layer.seen_caches.clear()
        _ = layer(x.detach().requires_grad_(True), past_key_values=sc)
        self.assertIsNone(layer.seen_caches[-1])


if __name__ == "__main__":
    unittest.main()
