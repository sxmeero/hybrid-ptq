"""CPU unit tests for Batch 4 MoE autograd engine and SparseMaskedExpertAdamW."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from hybrid_ptq.core.moe_autograd import (
    BucketedReconstructMoEFunction,
    LatentMoEWrapper,
    RoutedMoEEXL3Bank,
    SparseMaskedExpertAdamW,
    bucket_width_for_count,
    bucketed_reconstruct_moe,
    select_hot_expert_mask,
)
from hybrid_ptq.core.onq_trainer import DenseUnitLayer, EXL3LinearModule

PKG_ROOT = Path(__file__).resolve().parents[1]


def _make_linear_bank(
    num_experts: int,
    in_dim: int,
    out_dim: int,
    *,
    dtype: torch.dtype = torch.float64,
) -> nn.ModuleList:
    mods = nn.ModuleList()
    for _ in range(num_experts):
        lin = nn.Linear(in_dim, out_dim, bias=False).to(dtype=dtype)
        mods.append(lin)
    return mods


def _dense_moe_reference(
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    ups: nn.ModuleList,
    downs: nn.ModuleList,
    svh_up: torch.Tensor,
    svh_down: torch.Tensor,
    *,
    gates: nn.ModuleList | None = None,
    svh_gate: torch.Tensor | None = None,
    activation: str = "swiglu",
) -> torch.Tensor:
    num_tokens, hidden_dim = hidden_states.shape
    out = torch.zeros((num_tokens, hidden_dim), dtype=hidden_states.dtype)
    for t in range(num_tokens):
        for k in range(top_k_index.shape[1]):
            e = int(top_k_index[t, k].item())
            w = top_k_weights[t, k]
            x = hidden_states[t]
            u = (x @ ups[e].weight.t()) * svh_up[e]
            if activation == "swiglu":
                assert gates is not None and svh_gate is not None
                g = (x @ gates[e].weight.t()) * svh_gate[e]
                act = F.silu(g) * u
            else:
                act = F.relu(u).square()
            y = (act @ downs[e].weight.t()) * svh_down[e]
            out[t] = out[t] + y * w
    return out


class TestBucketWidthDynamic(unittest.TestCase):
    def test_dynamic_power_of_2_no_2048_cap(self):
        cases = [
            (0, 0),
            (1, 8),
            (8, 8),
            (9, 16),
            (1024, 1024),
            (1025, 2048),
            (2048, 2048),
            (2049, 4096),
            (4096, 4096),
            (4097, 8192),
        ]
        for count, expected in cases:
            self.assertEqual(bucket_width_for_count(count, min_bucket=8), expected)
        self.assertEqual(bucket_width_for_count(1, min_bucket=4), 4)
        self.assertEqual(bucket_width_for_count(4, min_bucket=4), 4)
        self.assertEqual(bucket_width_for_count(5, min_bucket=4), 8)
        with self.assertRaises(ValueError):
            bucket_width_for_count(-1)
        with self.assertRaises(ValueError):
            bucket_width_for_count(1, min_bucket=0)


class TestBucketedReconstructMoEGradcheckAndParity(unittest.TestCase):
    def test_gradcheck_swiglu_ragged_empty_experts_multitile(self):
        torch.manual_seed(101)
        E, K, T, H, inter = 6, 2, 11, 4, 3
        gates = _make_linear_bank(E, H, inter, dtype=torch.float64)
        ups = _make_linear_bank(E, H, inter, dtype=torch.float64)
        downs = _make_linear_bank(E, inter, H, dtype=torch.float64)
        # Deliberately skip expert 3 (empty) and create ragged counts across buckets (0, 1, 2, 5, 6, 8)
        top_k_index = torch.tensor(
            [
                [0, 1],
                [0, 2],
                [0, 4],
                [0, 5],
                [0, 1],
                [0, 2],
                [0, 4],
                [0, 5],
                [1, 2],
                [1, 4],
                [2, 5],
            ],
            dtype=torch.long,
        )
        # Ensure expert 3 is indeed empty.
        self.assertEqual(int((top_k_index == 3).sum().item()), 0)

        x = torch.randn(T, H, dtype=torch.float64, requires_grad=True)
        w = torch.randn(T, K, dtype=torch.float64, requires_grad=True)
        svh_g = (torch.randn(E, inter, dtype=torch.float64) * 0.2 + 1.0).requires_grad_(True)
        svh_u = (torch.randn(E, inter, dtype=torch.float64) * 0.2 + 1.0).requires_grad_(True)
        svh_d = (torch.randn(E, H, dtype=torch.float64) * 0.2 + 1.0).requires_grad_(True)

        def fn(x_in, w_in, sg, su, sd):
            return BucketedReconstructMoEFunction.apply(
                x_in,
                top_k_index,
                w_in,
                sg,
                su,
                sd,
                gates,
                ups,
                downs,
                "swiglu",
                2,
                4,
                None,
                None,
                None,
                None,
            )

        self.assertTrue(
            torch.autograd.gradcheck(
                fn,
                (x, w, svh_g, svh_u, svh_d),
                eps=1e-6,
                atol=1e-4,
                rtol=1e-3,
            )
        )

    def test_gradcheck_relu2_gateless_ragged_empty_experts(self):
        torch.manual_seed(202)
        E, K, T, H, inter = 5, 2, 9, 4, 3
        ups = _make_linear_bank(E, H, inter, dtype=torch.float64)
        downs = _make_linear_bank(E, inter, H, dtype=torch.float64)
        # Expert 2 is empty; counts are [6, 5, 0, 4, 3] across multiple buckets/tiles.
        top_k_index = torch.tensor(
            [
                [0, 1],
                [0, 3],
                [0, 4],
                [0, 1],
                [0, 3],
                [0, 4],
                [1, 3],
                [1, 4],
                [1, 3],
            ],
            dtype=torch.long,
        )
        self.assertEqual(int((top_k_index == 2).sum().item()), 0)

        x = torch.randn(T, H, dtype=torch.float64, requires_grad=True)
        w = torch.randn(T, K, dtype=torch.float64, requires_grad=True)
        svh_u = (torch.randn(E, inter, dtype=torch.float64) * 0.2 + 1.0).requires_grad_(True)
        svh_d = (torch.randn(E, H, dtype=torch.float64) * 0.2 + 1.0).requires_grad_(True)

        def fn(x_in, w_in, su, sd):
            return BucketedReconstructMoEFunction.apply(
                x_in,
                top_k_index,
                w_in,
                None,
                su,
                sd,
                None,
                ups,
                downs,
                "relu2",
                2,
                4,
                None,
                None,
                None,
                None,
            )

        self.assertTrue(
            torch.autograd.gradcheck(
                fn,
                (x, w, svh_u, svh_d),
                eps=1e-6,
                atol=1e-4,
                rtol=1e-3,
            )
        )

    def test_frozen_experts_b4_preserves_upstream_and_router_grads(self):
        torch.manual_seed(303)
        E, K, T, H, inter = 6, 2, 10, 5, 4
        gates = _make_linear_bank(E, H, inter, dtype=torch.float32)
        ups = _make_linear_bank(E, H, inter, dtype=torch.float32)
        downs = _make_linear_bank(E, inter, H, dtype=torch.float32)
        bank = RoutedMoEEXL3Bank(
            ups,
            downs,
            gates=gates,
            top_k=K,
            hidden_size=H,
            intermediate_size=inter,
            activation="swiglu",
            freeze=True,
            tile_size=2,
            min_bucket=4,
        )
        with torch.no_grad():
            bank.svh_gate.copy_(torch.randn(E, inter) * 0.2 + 1.0)
            bank.svh_up.copy_(torch.randn(E, inter) * 0.2 + 1.0)
            bank.svh_down.copy_(torch.randn(E, H) * 0.2 + 1.0)

        top_k_index = torch.tensor(
            [[0, 1], [1, 2], [2, 4], [4, 5], [0, 5], [0, 2], [1, 4], [1, 5], [2, 5], [0, 4]],
            dtype=torch.long,
        )
        x = torch.randn(T, H, dtype=torch.float32, requires_grad=True)
        w = torch.randn(T, K, dtype=torch.float32, requires_grad=True)
        x_ref = x.detach().clone().requires_grad_(True)
        w_ref = w.detach().clone().requires_grad_(True)

        y = bank(x, top_k_index, w)
        self.assertTrue(y.requires_grad)
        y_ref = _dense_moe_reference(
            x_ref,
            top_k_index,
            w_ref,
            ups,
            downs,
            bank.svh_up.detach(),
            bank.svh_down.detach(),
            gates=gates,
            svh_gate=bank.svh_gate.detach(),
            activation="swiglu",
        )
        loss_w = torch.randn_like(y)
        (y * loss_w).sum().backward()
        (y_ref * loss_w).sum().backward()

        self.assertLess((y - y_ref).abs().max().item(), 1e-5)
        self.assertLess((x.grad - x_ref.grad).abs().max().item(), 1e-5)
        self.assertLess((w.grad - w_ref.grad).abs().max().item(), 1e-5)
        self.assertIsNone(bank.svh_gate.grad)
        self.assertIsNone(bank.svh_up.grad)
        self.assertIsNone(bank.svh_down.grad)
        self.assertEqual(int(bank.last_expert_hits[3].item()), 0)
        self.assertEqual(int(bank.last_expert_hits.sum().item()), T * K)

    def test_zero_padded_row_gradient_contamination_vs_unpadded_ref(self):
        torch.manual_seed(404)
        E, K, T, H, inter = 6, 2, 11, 4, 3
        gates = _make_linear_bank(E, H, inter, dtype=torch.float64)
        ups = _make_linear_bank(E, H, inter, dtype=torch.float64)
        downs = _make_linear_bank(E, inter, H, dtype=torch.float64)
        # Counts: expert 0 -> 1 token (heavily padded to bucket 8), expert 3 -> 0 tokens.
        top_k_index = torch.tensor(
            [
                [0, 1],
                [1, 2],
                [1, 2],
                [1, 4],
                [1, 4],
                [2, 4],
                [2, 5],
                [4, 5],
                [4, 5],
                [5, 5],
                [1, 5],
            ],
            dtype=torch.long,
        )
        x = torch.randn(T, H, dtype=torch.float64, requires_grad=True)
        w = torch.randn(T, K, dtype=torch.float64, requires_grad=True)
        sg = (torch.randn(E, inter, dtype=torch.float64) * 0.2 + 1.0).requires_grad_(True)
        su = (torch.randn(E, inter, dtype=torch.float64) * 0.2 + 1.0).requires_grad_(True)
        sd = (torch.randn(E, H, dtype=torch.float64) * 0.2 + 1.0).requires_grad_(True)

        x_ref = x.detach().clone().requires_grad_(True)
        w_ref = w.detach().clone().requires_grad_(True)
        sg_ref = sg.detach().clone().requires_grad_(True)
        su_ref = su.detach().clone().requires_grad_(True)
        sd_ref = sd.detach().clone().requires_grad_(True)

        y = bucketed_reconstruct_moe(
            x,
            top_k_index,
            w,
            svh_gate=sg,
            svh_up=su,
            svh_down=sd,
            gate_layers=gates,
            up_layers=ups,
            down_layers=downs,
            activation="swiglu",
            tile_size=2,
            min_bucket=8,
        )
        y_ref = _dense_moe_reference(
            x_ref,
            top_k_index,
            w_ref,
            ups,
            downs,
            su_ref,
            sd_ref,
            gates=gates,
            svh_gate=sg_ref,
            activation="swiglu",
        )
        grad_out = torch.randn_like(y) * 10.0
        (y * grad_out).sum().backward()
        (y_ref * grad_out).sum().backward()

        self.assertLess((y - y_ref).abs().max().item(), 1e-6)
        self.assertLess((x.grad - x_ref.grad).abs().max().item(), 1e-6)
        self.assertLess((w.grad - w_ref.grad).abs().max().item(), 1e-6)
        self.assertLess((sg.grad - sg_ref.grad).abs().max().item(), 1e-6)
        self.assertLess((su.grad - su_ref.grad).abs().max().item(), 1e-6)
        self.assertLess((sd.grad - sd_ref.grad).abs().max().item(), 1e-6)
        # Empty expert 3 has strictly zero svh gradients.
        self.assertTrue(torch.equal(sg.grad[3], torch.zeros(inter, dtype=torch.float64)))
        self.assertTrue(torch.equal(su.grad[3], torch.zeros(inter, dtype=torch.float64)))
        self.assertTrue(torch.equal(sd.grad[3], torch.zeros(H, dtype=torch.float64)))

    def test_explicit_suh_grads_match_reference(self):
        torch.manual_seed(454)
        E, K, T, H, inter = 4, 2, 6, 4, 3
        gates = _make_linear_bank(E, H, inter, dtype=torch.float64)
        ups = _make_linear_bank(E, H, inter, dtype=torch.float64)
        downs = _make_linear_bank(E, inter, H, dtype=torch.float64)
        top_k_index = torch.tensor([[0, 1], [0, 3], [1, 3], [0, 1], [3, 0], [1, 0]])
        x = torch.randn(T, H, dtype=torch.float64, requires_grad=True)
        w = torch.randn(T, K, dtype=torch.float64, requires_grad=True)
        sg = (torch.randn(E, inter, dtype=torch.float64) * 0.2 + 1.0).requires_grad_(True)
        su = (torch.randn(E, inter, dtype=torch.float64) * 0.2 + 1.0).requires_grad_(True)
        sd = (torch.randn(E, H, dtype=torch.float64) * 0.2 + 1.0).requires_grad_(True)
        ug = (torch.randn(E, H, dtype=torch.float64) * 0.2 + 1.0).requires_grad_(True)
        uu = (torch.randn(E, H, dtype=torch.float64) * 0.2 + 1.0).requires_grad_(True)
        ud = (torch.randn(E, inter, dtype=torch.float64) * 0.2 + 1.0).requires_grad_(True)
        y = bucketed_reconstruct_moe(
            x,
            top_k_index,
            w,
            svh_gate=sg,
            svh_up=su,
            svh_down=sd,
            gate_layers=gates,
            up_layers=ups,
            down_layers=downs,
            suh_gate=ug,
            suh_up=uu,
            suh_down=ud,
            tile_size=2,
            min_bucket=4,
        )
        ug_ref = ug.detach().clone().requires_grad_(True)
        uu_ref = uu.detach().clone().requires_grad_(True)
        ud_ref = ud.detach().clone().requires_grad_(True)
        y_ref = torch.zeros((T, H), dtype=torch.float64)
        for t in range(T):
            for k in range(K):
                e = int(top_k_index[t, k].item())
                xt = x.detach()[t]
                g = ((xt * ug_ref[e]) @ gates[e].weight.t()) * sg.detach()[e]
                u = ((xt * uu_ref[e]) @ ups[e].weight.t()) * su.detach()[e]
                act = F.silu(g) * u
                yd = ((act * ud_ref[e]) @ downs[e].weight.t()) * sd.detach()[e]
                y_ref[t] = y_ref[t] + yd * w.detach()[t, k]
        go = torch.randn_like(y)
        (y * go).sum().backward()
        (y_ref * go).sum().backward()
        self.assertLess((ug.grad - ug_ref.grad).abs().max().item(), 1e-6)
        self.assertLess((uu.grad - uu_ref.grad).abs().max().item(), 1e-6)
        self.assertLess((ud.grad - ud_ref.grad).abs().max().item(), 1e-6)
        self.assertTrue(torch.equal(ug.grad[2], torch.zeros(H, dtype=torch.float64)))
        self.assertTrue(torch.equal(uu.grad[2], torch.zeros(H, dtype=torch.float64)))
        self.assertTrue(torch.equal(ud.grad[2], torch.zeros(inter, dtype=torch.float64)))

    def test_exl3_linear_module_sync_and_latent_moe_wrapper(self):
        torch.manual_seed(505)
        E, K, T, H_in, H_lat, inter = 4, 2, 7, 8, 4, 3

        def _make_exl3_list(in_d: int, out_d: int, prefix: str) -> nn.ModuleList:
            ml = nn.ModuleList()
            for e in range(E):
                unit = DenseUnitLayer(torch.randn(in_d, out_d, dtype=torch.float32) * 0.1)
                svh = torch.randn(out_d, dtype=torch.float32) * 0.2 + 1.0
                mod = EXL3LinearModule(unit, svh, f"{prefix}.{e}")
                with torch.no_grad():
                    mod.suh_mult.copy_(torch.randn(in_d, dtype=torch.float32) * 0.1 + 1.0)
                ml.append(mod)
            return ml

        ups = _make_exl3_list(H_lat, inter, "up")
        downs = _make_exl3_list(inter, H_lat, "down")
        bank = RoutedMoEEXL3Bank(
            ups,
            downs,
            top_k=K,
            hidden_size=H_lat,
            intermediate_size=inter,
            activation="relu2",
            tile_size=2,
            min_bucket=4,
        )
        # Verify bank extracted per-expert svh correctly.
        for e in range(E):
            self.assertTrue(torch.allclose(bank.svh_up[e], ups[e].svh))
            self.assertTrue(torch.allclose(bank.svh_down[e], downs[e].svh))

        # Verify sync_svh_to_experts and sync_svh_from_experts round-trip.
        with torch.no_grad():
            bank.svh_up.add_(0.25)
        synced = bank.sync_svh_to_experts()
        self.assertEqual(synced, 2 * E)
        for e in range(E):
            self.assertTrue(torch.allclose(bank.svh_up[e], ups[e].svh))

        with torch.no_grad():
            downs[1].svh.mul_(1.5)
        bank.sync_svh_from_experts()
        self.assertTrue(torch.allclose(bank.svh_down[1], downs[1].svh))

        # End-to-end LatentMoEWrapper forward/backward check vs per-expert EXL3LinearModule calls.
        fc1 = nn.Linear(H_in, H_lat, bias=False)
        fc2 = nn.Linear(H_lat, H_in, bias=False)
        wrapper = LatentMoEWrapper(fc1, bank, fc2)
        top_k_index = torch.tensor([[0, 1], [1, 2], [2, 3], [0, 3], [0, 2], [1, 3], [0, 1]])
        x = torch.randn(T, H_in, requires_grad=True)
        w = torch.rand(T, K, requires_grad=True)
        y = wrapper(x, top_k_index, w)

        # Reference using EXL3LinearModule.forward directly.
        lat_ref = fc1(x.detach())
        routed_ref = torch.zeros_like(lat_ref)
        for t in range(T):
            for k in range(K):
                e = int(top_k_index[t, k].item())
                u = ups[e](lat_ref[t : t + 1])
                act = F.relu(u).square()
                d = downs[e](act)
                routed_ref[t] += d.squeeze(0) * w.detach()[t, k]
        y_ref = fc2(routed_ref)
        self.assertLess((y - y_ref).abs().max().item(), 1e-5)

        y.square().sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertIsNotNone(w.grad)
        self.assertIsNotNone(bank.svh_up.grad)
        self.assertIsNotNone(bank.svh_down.grad)
        self.assertIsNotNone(fc1.weight.grad)
        self.assertIsNotNone(fc2.weight.grad)

    def test_no_assert_in_moe_autograd_module(self):
        src_path = PKG_ROOT / "core" / "moe_autograd.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"), str(src_path))
        asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        self.assertEqual(asserts, [])


class TestSparseMaskedExpertAdamW(unittest.TestCase):
    def test_hot_update_cold_bitwise_unchanged_and_anchored_l2(self):
        torch.manual_seed(606)
        E, D = 6, 4
        p = nn.Parameter(torch.randn(E, D, dtype=torch.float32) + 1.0)
        p_init = p.detach().clone()
        hits = torch.tensor([100, 63, 64, 0, 200, 10], dtype=torch.int64)
        opt = SparseMaskedExpertAdamW(
            [{"param": p, "role": "down", "activation": "swiglu"}],
            lr=1e-2,
            anchor_l2=0.1,
            min_hits=64,
        )
        # Displace param from anchor on both hot & cold experts to prove cold gets zero L2 drift.
        with torch.no_grad():
            p.add_(0.5)
        p_before = p.detach().clone()
        p.grad = torch.randn(E, D, dtype=torch.float32)
        stats = opt.step(hits, grad_clip=0.0)
        self.assertTrue(stats["stepped"])
        self.assertEqual(stats["active_experts"], 3)
        self.assertEqual(stats["cold_experts"], 3)

        # Hot experts (0, 2, 4) changed and step_e incremented.
        for e in (0, 2, 4):
            self.assertFalse(torch.equal(p[e], p_before[e]))
            self.assertEqual(int(opt.step_e[e].item()), 1)
            self.assertGreater(float(opt.state[p]["exp_avg_sq"][e].sum().item()), 0.0)

        # Cold experts (1, 3, 5) are bitwise unchanged with zero step and zero moments.
        for e in (1, 3, 5):
            self.assertTrue(torch.equal(p[e], p_before[e]))
            self.assertEqual(int(opt.step_e[e].item()), 0)
            self.assertTrue(torch.equal(opt.state[p]["exp_avg"][e], torch.zeros(D)))
            self.assertTrue(torch.equal(opt.state[p]["exp_avg_sq"][e], torch.zeros(D)))

        # Anchor matches initial p before displacement.
        self.assertTrue(torch.equal(opt.state[p]["anchor"], p_init))

        # Round-trip state_dict / load_state_dict.
        sd = opt.state_dict()
        opt2 = SparseMaskedExpertAdamW(
            [{"param": p, "role": "down", "activation": "swiglu"}],
            lr=1e-4,
            min_hits=64,
        )
        opt2.load_state_dict(sd)
        self.assertTrue(torch.equal(opt2.step_e, opt.step_e))
        self.assertTrue(torch.equal(opt2.state[p]["exp_avg"], opt.state[p]["exp_avg"]))
        self.assertTrue(torch.equal(opt2.state[p]["anchor"], p_init))

    def test_relu2_up_half_lr_vs_down(self):
        torch.manual_seed(707)
        E, D = 4, 5
        init = torch.ones(E, D, dtype=torch.float32)
        p_up = nn.Parameter(init.clone())
        p_down = nn.Parameter(init.clone())
        opt = SparseMaskedExpertAdamW(
            [
                {"param": p_up, "role": "up", "activation": "relu2"},
                {"param": p_down, "role": "down", "activation": "relu2"},
            ],
            lr=2e-2,
            anchor_l2=0.0,
            min_hits=10,
            relu2_up_lr_scale=0.5,
        )
        g = torch.randn(E, D, dtype=torch.float32)
        p_up.grad = g.clone()
        p_down.grad = g.clone()
        hits = torch.tensor([20, 20, 5, 20], dtype=torch.int64)
        stats = opt.step(hits, grad_clip=0.0)
        self.assertTrue(stats["stepped"])

        delta_up = p_up.detach() - init
        delta_down = p_down.detach() - init
        self.assertTrue(torch.allclose(delta_up, 0.5 * delta_down, atol=1e-7, rtol=1e-6))
        self.assertTrue(torch.equal(delta_up[2], torch.zeros(D)))
        self.assertTrue(torch.equal(delta_down[2], torch.zeros(D)))

    def test_hot_expert_mask_halves_state_and_freezes_masked(self):
        torch.manual_seed(808)
        E, D = 8, 6
        cumulative = torch.tensor([5, 100, 10, 100, 2, 50, 80, 1], dtype=torch.int64)
        mask = select_hot_expert_mask(cumulative, keep_fraction=0.5)
        self.assertEqual(int(mask.sum().item()), 4)
        # Expected top-4: experts 1 (100), 3 (100), 6 (80), 5 (50).
        self.assertEqual(mask.nonzero().reshape(-1).tolist(), [1, 3, 5, 6])

        # Tie-breaking check: lowest indices win.
        tie_mask = select_hot_expert_mask(torch.tensor([5, 5, 5, 5]), keep_fraction=0.5)
        self.assertEqual(tie_mask.nonzero().reshape(-1).tolist(), [0, 1])

        p = nn.Parameter(torch.randn(E, D, dtype=torch.float32))
        p_before = p.detach().clone()
        opt = SparseMaskedExpertAdamW(
            [{"param": p, "role": "up", "activation": "swiglu"}],
            lr=1e-2,
            min_hits=10,
            hot_expert_mask=mask,
        )
        # State tensors allocated ONLY for E_hot=4 rows.
        self.assertEqual(opt.state[p]["exp_avg"].shape, (4, D))
        self.assertEqual(opt.state[p]["exp_avg_sq"].shape, (4, D))
        self.assertEqual(opt.state[p]["anchor"].shape, (4, D))
        self.assertEqual(opt.step_e.shape, (4,))

        p.grad = torch.randn(E, D, dtype=torch.float32)
        # Even though all experts have hits >= min_hits, masked-out experts stay frozen.
        hits = torch.full((E,), 100, dtype=torch.int64)
        stats = opt.step(hits, grad_clip=0.5)
        self.assertTrue(stats["stepped"])
        self.assertEqual(stats["active_experts"], 4)
        self.assertEqual(stats["cold_experts"], 4)
        for e in (0, 2, 4, 7):
            self.assertTrue(torch.equal(p[e], p_before[e]))
        for e in (1, 3, 5, 6):
            self.assertFalse(torch.equal(p[e], p_before[e]))

    def test_non_finite_grad_skips_cleanly_without_corrupting_state(self):
        torch.manual_seed(909)
        E, D = 4, 3
        p = nn.Parameter(torch.ones(E, D, dtype=torch.float32))
        opt = SparseMaskedExpertAdamW(
            [{"param": p, "role": "down", "activation": "swiglu"}],
            lr=1e-2,
            min_hits=4,
        )
        hits = torch.tensor([10, 10, 0, 10], dtype=torch.int64)
        p.grad = torch.randn(E, D)
        self.assertTrue(opt.step(hits)["stepped"])

        p_snap = p.detach().clone()
        m_snap = opt.state[p]["exp_avg"].clone()
        v_snap = opt.state[p]["exp_avg_sq"].clone()
        s_snap = opt.step_e.clone()

        bad_grad = torch.randn(E, D)
        bad_grad[1, 2] = float("nan")
        p.grad = bad_grad
        stats = opt.step(hits)
        self.assertFalse(stats["stepped"])
        self.assertEqual(stats["reason"], "non_finite_grad")
        self.assertTrue(torch.equal(p.detach(), p_snap))
        self.assertTrue(torch.equal(opt.state[p]["exp_avg"], m_snap))
        self.assertTrue(torch.equal(opt.state[p]["exp_avg_sq"], v_snap))
        self.assertTrue(torch.equal(opt.step_e, s_snap))

        # Verify zero_grad clears gradients cleanly.
        opt.zero_grad(set_to_none=True)
        self.assertIsNone(p.grad)


if __name__ == "__main__":
    unittest.main()
