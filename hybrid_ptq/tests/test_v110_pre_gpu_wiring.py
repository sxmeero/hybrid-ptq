"""CPU unit tests for v1.1.0 pre-GPU wiring (Fixes 1, 2, 3, 4, 5, 8, and calib_builder)."""

from __future__ import annotations

import contextlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from hybrid_ptq.core import accept_gate, calib_builder, tbptt_cache
from hybrid_ptq.core import onq_trainer as ot
from hybrid_ptq.core import qwen4_onq as q4


@contextlib.contextmanager
def _temp_modules(mapping: dict[str, types.ModuleType]):
    """Temporarily insert/override only the named modules without rolling back lazy torch imports."""
    missing = object()
    saved = {k: sys.modules.get(k, missing) for k in mapping}
    sys.modules.update(mapping)
    try:
        yield
    finally:
        for k, prev in saved.items():
            if prev is missing:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev  # type: ignore[assignment]


def _make_payload(
    seg_lens: list[int],
    domains: list[str],
    *,
    vocab_size: int = 32,
    topk: int = 4,
    valid_vocab: int | None = 32,
    doc_ids: list[str] | None = None,
    seed: int = 0,
    gen_masks: list[torch.Tensor] | None = None,
) -> dict:
    gen = torch.Generator().manual_seed(seed)
    total = sum(seg_lens)
    input_ids = torch.randint(0, vocab_size, (total,), generator=gen, dtype=torch.long)
    logits = torch.randn((total, vocab_size), generator=gen)
    lp = torch.log_softmax(logits, dim=-1)
    top_lp, top_i = torch.topk(lp, k=topk, dim=-1)
    tail = (1.0 - top_lp.exp().sum(dim=-1)).clamp_min(1e-6)
    if gen_masks is not None:
        gm = torch.cat([m.bool() for m in gen_masks], dim=0)
    else:
        gm = torch.ones(total, dtype=torch.bool)
    payload: dict = {
        "input_ids": input_ids,
        "idx": top_i.to(torch.int32),
        "logp": top_lp.to(torch.float16),
        "tail": tail.float(),
        "gen_mask": gm,
        "seg_lens": list(seg_lens),
        "seg_domains": list(domains),
        "seg_sources": [f"src_{i}" for i in range(len(seg_lens))],
    }
    if valid_vocab is not None:
        payload["valid_vocab"] = valid_vocab
    if doc_ids is not None:
        payload["doc_ids"] = list(doc_ids)
    return payload


def _make_fake_linear_exl3(in_f: int, out_f: int, seed: int = 0) -> ot.EXL3LinearModule:
    gen = torch.Generator().manual_seed(seed)
    w = torch.randn((in_f, out_f), generator=gen) * 0.1
    unit = ot.DenseUnitLayer(w)
    svh = torch.ones(out_f, dtype=torch.float32)
    return ot.EXL3LinearModule(unit, svh, key=f"lin_{in_f}_{out_f}_{seed}")


class _MockQwen35Model(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, seed: int = 0):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        with torch.no_grad():
            self.embed_tokens.weight.copy_(
                torch.randn((vocab_size, hidden_size), generator=gen) * 0.1
            )
        self.proj = ot.EXL3LinearModule(
            ot.DenseUnitLayer(torch.randn((hidden_size, hidden_size), generator=gen) * 0.1),
            torch.ones(hidden_size, dtype=torch.float32),
            key="model.language_model.layers.0.proj",
        )
        self.norm = ot.TrainableRMSNorm(1e-6, torch.zeros(hidden_size))
        self.layers = nn.ModuleList([])

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        past_key_values=None,
        cache_position=None,
        use_cache: bool = False,
    ):
        _ = (past_key_values, cache_position, use_cache)
        h = self.proj(inputs_embeds.float())
        h = self.norm(h)
        return SimpleNamespace(last_hidden_state=h, past_key_values=None)


class _MockQwen35Student(nn.Module):
    def __init__(self, vocab_size: int = 32, hidden_size: int = 8, seed: int = 0):
        super().__init__()
        self.model = _MockQwen35Model(vocab_size, hidden_size, seed=seed)


class _RecordingNG:
    def __init__(self, ple_dim: int = 8, ctx_len: int = 2):
        self.ple_dim = ple_dim
        self.ctx_len = ctx_len
        self.recorded_hists: list[torch.Tensor] = []

    def forward(self, hist: torch.Tensor, _params: dict) -> torch.Tensor:
        self.recorded_hists.append(hist.detach().clone())
        # Deterministic embedding depending on real token values so prefix history affects output.
        vals = hist[:, self.ctx_len :].float().unsqueeze(-1)
        prev = hist[:, : hist.shape[1] - self.ctx_len].float().unsqueeze(-1)
        base = (vals * 0.01 + prev * 0.02).expand(-1, -1, self.ple_dim)
        return base.contiguous()


class _CheckpointedMockBlock(nn.Module):
    """Minimal GradientCheckpointingLayer-compatible block verifying SnapshotHybridCache safety."""

    def __init__(self, hidden_size: int, seed: int = 0):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.hidden_size = hidden_size
        self.w = nn.Parameter(torch.randn((hidden_size, hidden_size), generator=gen) * 0.1)
        self.gradient_checkpointing = True
        self._gradient_checkpointing_func = lambda fn, *args, **kwargs: checkpoint(
            fn, *args, use_reentrant=False, **kwargs
        )
        self.seen_cache_types: list[str] = []
        self.seen_past_lens: list[int] = []

    def __call__(self, x, *args, **kwargs):
        pkv = kwargs.get("past_key_values")
        if self.gradient_checkpointing and self.training and pkv is not None:
            # Mimic HF GradientCheckpointingLayer stripping past_key_values unless context manager patches __call__.
            kwargs = {k: v for k, v in kwargs.items() if k != "past_key_values"}
            return self._gradient_checkpointing_func(self.forward, x, *args, **kwargs)
        return self.forward(x, *args, **kwargs)

    def forward(self, x: torch.Tensor, *, past_key_values=None):
        if past_key_values is None:
            self.seen_cache_types.append("None")
            return x @ self.w
        self.seen_cache_types.append(type(past_key_values).__name__)
        if isinstance(past_key_values, tbptt_cache.SnapshotHybridCache):
            past_len = past_key_values.get_seq_length(0)
            self.seen_past_lens.append(past_len)
            # Perform read-only functional concat against snapshot KV and indexer keys.
            k_full, _v_full = past_key_values.update(x, x, layer_idx=0)
            _ = past_key_values.update_indexer_keys(x[:, :1, :], layer_idx=0)
            rec = past_key_values.get_recurrent_state(0, device=x.device)
            _ = past_key_values.update_conv_state(
                x.transpose(1, 2), layer_idx=0, conv_kernel_size=2
            )
            bias = rec.mean(dim=-1, keepdim=True) if rec is not None else 0.0
            return (x @ self.w) + 0.01 * k_full[:, : x.shape[1], :] + 0.01 * bias
        return x @ self.w


class _MockQwen4Model(nn.Module):
    def __init__(
        self,
        vocab_size: int = 32,
        hidden_size: int = 8,
        *,
        with_moe: bool = False,
        with_ple: bool = False,
        with_ckpt_block: bool = False,
        freeze_experts: bool = False,
        seed: int = 0,
    ):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        with torch.no_grad():
            self.embed_tokens.weight.copy_(
                torch.randn((vocab_size, hidden_size), generator=gen) * 0.1
            )
        self.proj = ot.EXL3LinearModule(
            ot.DenseUnitLayer(torch.randn((hidden_size, hidden_size), generator=gen) * 0.1),
            torch.ones(hidden_size, dtype=torch.float32),
            key="model.language_model.layers.0.proj",
        )
        self.norm = q4.TrainableRMSNormQ4(1e-6, torch.zeros(hidden_size))
        self.layers = nn.ModuleList([])
        self.ng_recorder = None
        self.ple_embedding = None
        if with_ple:
            self.ng_recorder = _RecordingNG(ple_dim=hidden_size, ctx_len=2)
            self.ple_embedding = q4.Qwen4NgramEmbeddingEXL3(
                self.ng_recorder,
                context_len=2,
                eos_token_id=q4.NGRAM_EOS,
                heads_per_ngram=2,
                ngram_size=3,
                ple_embed_dim=hidden_size,
            )
        self.ckpt_block = (
            _CheckpointedMockBlock(hidden_size, seed=seed + 5) if with_ckpt_block else None
        )
        self.experts = None
        if with_moe:
            gates = nn.ModuleList(
                [
                    _make_fake_linear_exl3(hidden_size, hidden_size, seed=seed + 10 + i)
                    for i in range(2)
                ]
            )
            ups = nn.ModuleList(
                [
                    _make_fake_linear_exl3(hidden_size, hidden_size, seed=seed + 20 + i)
                    for i in range(2)
                ]
            )
            downs = nn.ModuleList(
                [
                    _make_fake_linear_exl3(hidden_size, hidden_size, seed=seed + 30 + i)
                    for i in range(2)
                ]
            )
            self.experts = q4.Qwen4RoutedExpertsEXL3(
                gates,
                ups,
                downs,
                top_k=1,
                hidden_size=hidden_size,
                intermediate_size=hidden_size,
                freeze=freeze_experts,
            )
            for mod_list in (gates, ups, downs):
                for mod in mod_list:
                    mod.svh.requires_grad_(False)
                    mod.suh_mult.requires_grad_(False)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        ple_input_ids: torch.Tensor | None = None,
        past_key_values=None,
        cache_position=None,
        use_cache: bool = False,
    ):
        _ = cache_position
        h = inputs_embeds.float()
        if self.ple_embedding is not None and ple_input_ids is not None:
            ple = self.ple_embedding(ple_input_ids, cache=past_key_values)
            h = h + ple.float()
        if self.ckpt_block is not None:
            h = self.ckpt_block(h, past_key_values=past_key_values)
        else:
            h = self.proj(h)
        if self.experts is not None:
            bsz, seqlen, _hd = h.shape
            top_idx = (torch.arange(bsz * seqlen, device=h.device) % 2).view(bsz, seqlen, 1)
            top_w = torch.ones((bsz, seqlen, 1), dtype=h.dtype, device=h.device)
            h = h + self.experts(h, top_idx, top_w)
        h = self.norm(h)
        new_cache = None
        if use_cache:
            prev_len = 0 if past_key_values is None else int(past_key_values["past_len"])
            seq_end = prev_len + int(h.shape[1])
            k_cat = (
                h.detach().clone()
                if past_key_values is None
                else torch.cat([past_key_values["key_cache"][0], h.detach()], dim=1)
            )
            v_cat = (
                h.detach().clone()
                if past_key_values is None
                else torch.cat([past_key_values["value_cache"][0], h.detach()], dim=1)
            )
            idx_k = (
                h[:, :1, :].detach().clone()
                if past_key_values is None
                else torch.cat(
                    [past_key_values["indexer_key_cache"][0], h[:, :1, :].detach()], dim=1
                )
            )
            new_cache = {
                "past_len": seq_end,
                "key_cache": {0: k_cat},
                "value_cache": {0: v_cat},
                "recurrent_states": {0: h[:, -1, :].detach().float().clone()},
                "conv_states": {0: h[:, -2:, :].transpose(1, 2).detach().clone()},
                "ple_conv_state": h[:, -1:, :].detach().clone(),
                "indexer_key_cache": {0: idx_k},
            }
        return SimpleNamespace(last_hidden_state=h, past_key_values=new_cache)


class _MockQwen4Student(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.model = _MockQwen4Model(**kwargs)


def _mock_doc_records(
    doc_ids: list[str],
    domains: list[str],
    kl_vals: list[float],
    tokens: int = 100,
    pooled_p999: float = 0.5,
) -> tuple[list[dict], float]:
    docs = [
        {
            "doc_id": d,
            "domain": dom,
            "tokens": int(tokens),
            "kl_sum": float(v) * float(tokens),
            "is_long": False,
        }
        for d, dom, v in zip(doc_ids, domains, kl_vals, strict=True)
    ]
    return docs, float(pooled_p999)


def _make_summary_from_docs(docs: list[dict], pooled_p999: float = 0.5, top1: float = 0.8) -> dict:
    by_dom: dict[str, list[dict]] = {}
    for d in docs:
        by_dom.setdefault(d["domain"], []).append(d)
    domains_out = {}
    tot_kl = 0.0
    tot_tok = 0
    for dom, items in by_dom.items():
        dk = sum(x["kl_sum"] for x in items)
        dt = sum(x["tokens"] for x in items)
        tot_kl += dk
        tot_tok += dt
        m = dk / max(dt, 1)
        domains_out[dom] = {
            "count": dt,
            "mean": m,
            "median": m,
            "p99": m,
            "p99_9": pooled_p999,
            "max": pooled_p999,
            "top1": top1,
        }
    pm = tot_kl / max(tot_tok, 1)
    return {
        "domains": domains_out,
        "pooled": {
            "count": tot_tok,
            "mean": pm,
            "median": pm,
            "p99": pm,
            "p99_9": pooled_p999,
            "max": pooled_p999,
            "top1": top1,
        },
    }


class TestFix1VramAutoDetectAndEChunk(unittest.TestCase):
    def test_resolve_device_vram_gb(self):
        with mock.patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(ot.resolve_device_vram_gb("cuda:0", "auto"), 24.0)
            self.assertEqual(ot.resolve_device_vram_gb("cpu", None), 24.0)
            self.assertEqual(ot.resolve_device_vram_gb("cpu", ""), 24.0)

        props_24 = SimpleNamespace(total_memory=24 * 1024**3)
        props_40 = SimpleNamespace(total_memory=40 * 1024**3)
        props_80 = SimpleNamespace(total_memory=80 * 1024**3)
        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.get_device_properties", return_value=props_24),
        ):
            self.assertAlmostEqual(ot.resolve_device_vram_gb("cuda:0", "auto"), 24.0, places=4)
        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.get_device_properties", return_value=props_40),
        ):
            self.assertAlmostEqual(ot.resolve_device_vram_gb("cuda:0", "auto"), 40.0, places=4)
            # Explicit CPU device does not query CUDA.
            self.assertEqual(ot.resolve_device_vram_gb("cpu", "auto"), 24.0)

        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.get_device_properties", return_value=props_80),
        ):
            self.assertAlmostEqual(ot.resolve_device_vram_gb("cuda:0", None), 80.0, places=4)

        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.get_device_properties", side_effect=RuntimeError("bad device")),
        ):
            self.assertEqual(ot.resolve_device_vram_gb("cuda:99", "auto"), 24.0)

        # Explicit overrides
        self.assertEqual(ot.resolve_device_vram_gb("cpu", 40.0), 40.0)
        self.assertEqual(ot.resolve_device_vram_gb("cpu", "80"), 80.0)
        self.assertAlmostEqual(ot.resolve_device_vram_gb("cpu", "48.5"), 48.5, places=4)

        for bad in (0, -1, "-5", "nan", "inf", "-inf", float("nan"), float("inf"), True, "nope"):
            with self.assertRaises(ValueError):
                ot.resolve_device_vram_gb("cpu", bad)  # type: ignore[arg-type]

    def test_vram_threading_in_27b_and_qwen4_chunk_planners(self):
        ids = torch.arange(16, dtype=torch.long)
        # Qwen4 chunk planner: 40 GB accepts chunk_len=8192; 24 GB rejects it.
        chunks_40 = q4.plan_qwen4_tbptt_chunks(
            ids, chunk_len=8192, prefix_no_grad_len=4, device_vram_gb=40.0
        )
        self.assertGreaterEqual(len(chunks_40), 2)
        with self.assertRaises(ValueError):
            q4.plan_qwen4_tbptt_chunks(
                ids, chunk_len=8192, prefix_no_grad_len=4, device_vram_gb=24.0
            )

        # onq_trainer._train_segment_27b threads device_vram_gb into tbptt_cache.plan_tbptt_chunks.
        student = _MockQwen35Student(vocab_size=32, hidden_size=8, seed=1)
        lm_head = _make_fake_linear_exl3(8, 32, seed=2)
        payload = _make_payload([16], ["prose"], vocab_size=32, topk=4, seed=3)
        seg = ot.slice_segments(payload)[0]

        seen_vram: list[float] = []
        real_plan = tbptt_cache.plan_tbptt_chunks

        def _spy_plan(*args, **kwargs):
            seen_vram.append(float(kwargs.get("device_vram_gb", -1.0)))
            return real_plan(*args, **kwargs)

        with mock.patch("hybrid_ptq.core.tbptt_cache.plan_tbptt_chunks", side_effect=_spy_plan):
            ot._train_segment_27b(
                student,
                lm_head,
                seg,
                cap=16,
                chunk_len=8192,
                prefix_no_grad_len=4,
                lm_head_chunk=8,
                student_topk=4,
                loss_scale=1.0,
                device="cpu",
                valid_vocab=32,
                device_vram_gb=40.0,
            )
            self.assertEqual(seen_vram[-1], 40.0)
            with self.assertRaises(ValueError):
                ot._train_segment_27b(
                    student,
                    lm_head,
                    seg,
                    cap=16,
                    chunk_len=8192,
                    prefix_no_grad_len=4,
                    lm_head_chunk=8,
                    student_topk=4,
                    loss_scale=1.0,
                    device="cpu",
                    valid_vocab=32,
                    device_vram_gb=24.0,
                )
            self.assertEqual(seen_vram[-1], 24.0)

    def test_qwen4_e_chunk_validation_and_threading_into_tile_size(self):
        with self.assertRaises(ValueError):
            q4.main(
                [
                    "--hf-dir",
                    "x",
                    "--exl3-dir",
                    "y",
                    "--work-dir",
                    "z",
                    "--calib-train",
                    "t",
                    "--calib-eval",
                    "e",
                    "--e-chunk",
                    "0",
                ]
            )
        with self.assertRaises(ValueError):
            q4.main(
                [
                    "--hf-dir",
                    "x",
                    "--exl3-dir",
                    "y",
                    "--work-dir",
                    "z",
                    "--calib-train",
                    "t",
                    "--calib-eval",
                    "e",
                    "--e-chunk",
                    "-1",
                ]
            )
        with self.assertRaises(ValueError):
            q4.build_student_qwen4("x", "y", device="cpu", e_chunk=0)
        with self.assertRaises(ValueError):
            q4.build_student_qwen4("x", "y", device="cpu", e_chunk=-4)

        # Stub minimal exllamav3 + transformers.models.qwen4_exp to prove e_chunk reaches tile_size.
        class _FakeTextCfg:
            def __init__(self, **_kw):
                self.hidden_size = 4
                self.moe_intermediate_size = 4
                self.num_hidden_layers = 1
                self.num_experts = 2
                self.num_experts_per_tok = 1
                self.ple_layer_ids = []

        class _FakeMLP(nn.Module):
            def __init__(self):
                super().__init__()
                self.experts = nn.Identity()

        class _FakeLayer(nn.Module):
            def __init__(self):
                super().__init__()
                self.mlp = _FakeMLP()
                self.ple = None

        class _FakeInnerModel(nn.Module):
            def __init__(self, cfg):
                super().__init__()
                self.config = cfg
                self.layers = nn.ModuleList([_FakeLayer()])
                self.embed_tokens = nn.Embedding(8, 4)
                self.rotary_emb = nn.Identity()

        class _FakeForCausalLM(nn.Module):
            def __init__(self, cfg):
                super().__init__()
                self.config = cfg
                self.model = _FakeInnerModel(cfg)
                self.lm_head = nn.Linear(4, 8, bias=False)

            def gradient_checkpointing_enable(self, **_kw):
                return None

        class _FakeInnerEXL3:
            def __init__(self, _cfg, in_f, out_f, *_a, suh, svh, **_kw):
                self.in_features = in_f
                self.out_features = out_f
                self.suh = suh
                self.svh = svh
                self.bias = None

        class _FakeConfig:
            @classmethod
            def from_directory(cls, _d):
                return cls()

        fake_tensors: dict[str, torch.Tensor] = {}
        for e in range(2):
            for kind in ("gate_proj", "up_proj", "down_proj"):
                base = f"model.language_model.layers.0.mlp.experts.{e}.{kind}"
                fake_tensors[base + ".suh"] = torch.ones(4)
                fake_tensors[base + ".svh"] = torch.ones(4)
                fake_tensors[base + ".trellis"] = torch.zeros(1)

        exl3_mod = types.ModuleType("exllamav3")
        exl3_mod.Config = _FakeConfig  # type: ignore[attr-defined]
        exl3_q_mod = types.ModuleType("exllamav3.modules.quant.exl3")
        exl3_q_mod.LinearEXL3 = _FakeInnerEXL3  # type: ignore[attr-defined]
        exl3_m_mod = types.ModuleType("exllamav3.modules")
        exl3_mq_mod = types.ModuleType("exllamav3.modules.quant")
        tf_q4_cfg = types.ModuleType("transformers.models.qwen4_exp.configuration_qwen4_exp")
        tf_q4_cfg.Qwen4ExpTextConfig = _FakeTextCfg  # type: ignore[attr-defined]
        tf_q4_mdl = types.ModuleType("transformers.models.qwen4_exp.modeling_qwen4_exp")
        tf_q4_mdl.Qwen4ExpForCausalLM = _FakeForCausalLM  # type: ignore[attr-defined]
        tf_q4_mdl.Qwen4ExpTextRMSNorm = type("RMSNorm", (nn.Module,), {})  # type: ignore[attr-defined]
        tf_q4_mdl.Qwen4ExpTextRMSNormGated = type("RMSNormGated", (nn.Module,), {})  # type: ignore[attr-defined]
        tf_q4_mdl.Qwen4ExpTextRotaryEmbedding = lambda _cfg: nn.Identity()  # type: ignore[attr-defined]

        def _fake_materialize(model, _tensors, device="cpu", **_kw):
            for name, p in list(model.named_parameters()):
                if p.device.type != "meta":
                    continue
                new_p = nn.Parameter(
                    torch.zeros(p.shape, dtype=torch.float32, device=device),
                    requires_grad=p.requires_grad,
                )
                if "." in name:
                    parent_name, attr = name.rsplit(".", 1)
                    parent = model.get_submodule(parent_name)
                else:
                    parent, attr = model, name
                parent._parameters[attr] = new_p

        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "config.json").write_text("{}", encoding="utf-8")
            with (
                _temp_modules(
                    {
                        "exllamav3": exl3_mod,
                        "exllamav3.modules": exl3_m_mod,
                        "exllamav3.modules.quant": exl3_mq_mod,
                        "exllamav3.modules.quant.exl3": exl3_q_mod,
                        "transformers.models.qwen4_exp": types.ModuleType(
                            "transformers.models.qwen4_exp"
                        ),
                        "transformers.models.qwen4_exp.configuration_qwen4_exp": tf_q4_cfg,
                        "transformers.models.qwen4_exp.modeling_qwen4_exp": tf_q4_mdl,
                    }
                ),
                mock.patch.object(q4, "load_text_exl3_tensors", return_value=fake_tensors),
                mock.patch.object(q4, "materialize_nonquant", side_effect=_fake_materialize),
                mock.patch("hybrid_ptq.core.fp32_state.patch_hf_gdn_fp32", return_value={}),
            ):
                student, _em, _nm, _sp, _np = q4.build_student_qwen4(
                    td, td, device="cpu", e_chunk=32
                )
            experts = student.model.layers[0].mlp.experts
            self.assertIsInstance(experts, q4.Qwen4RoutedExpertsEXL3)
            self.assertEqual(experts.tile_size, 32)


class TestFix2LockboxGateV2Wiring(unittest.TestCase):
    def _base_args(self, td: Path, *, calib_lockbox: str | None = None) -> SimpleNamespace:
        return SimpleNamespace(
            hf_dir=str(td / "hf"),
            exl3_dir=str(td / "exl3"),
            work_dir=str(td / "work"),
            out_dir=str(td / "export"),
            calib_train=str(td / "train.pt"),
            calib_eval=str(td / "eval.pt"),
            calib_lockbox=calib_lockbox,
            lockbox_resamples=200,
            rollout_targets=None,
            steps=1,
            grad_accum=1,
            lr_svh=2.5e-4,
            lr_norm=2.5e-5,
            dense_anchor_l2=0.0,
            warmup_frac=0.08,
            grad_clip=0.5,
            seq_len=32,
            chunk_len=32,
            device_vram_gb="auto",
            enable_tbptt=False,
            e_chunk=64,
            teacher_topk=4,
            student_topk=4,
            lm_head_chunk=8,
            mid_steps="",
            mid_eval_steps="",
            alpha_fallback=[1.0],
            no_alpha_fallback=True,
            p99_9_tol=0.02,
            domain_regression_tol=0.02,
            require_all_domains_drop=True,
            require_top1_nonregress=True,
            gate_min_rel_drop=0.0,
            seed=123,
            device="cpu",
            trust_remote_code=False,
            valid_vocab=32,
            raw_padded_vocab=False,
            eval=True,
            export=True,
            freeze_routed_experts=False,
            parity_tokens=16,
            parity_min_top1=0.95,
            parity_max_abs=5.0,
            parity_max_logp_mae=0.03,
            lr_expert_svh=1e-4,
            expert_min_hits=1,
            expert_anchor_l2=1e-2,
        )

    def test_cli_lockbox_resamples_validation(self):
        for fn in (ot.main, q4.main):
            with self.assertRaises(ValueError):
                fn(
                    [
                        "--hf-dir",
                        "x",
                        "--exl3-dir",
                        "y",
                        "--work-dir",
                        "z",
                        "--calib-train",
                        "t",
                        "--calib-eval",
                        "e",
                        "--calib-lockbox",
                        "lb.pt",
                        "--lockbox-resamples",
                        "50",
                    ]
                )

    def _run_onq_trainer_lockbox_case(self, lockbox_pass: bool) -> None:
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            torch.save(
                _make_payload([8, 8], ["prose", "code"], doc_ids=["tr0", "tr1"], seed=1),
                td / "train.pt",
            )
            torch.save(
                _make_payload([8] * 4, ["prose", "prose", "code", "code"], seed=2),
                td / "eval.pt",
            )
            torch.save(
                _make_payload([8] * 6, ["prose"] * 3 + ["code"] * 3, seed=3),
                td / "lockbox.pt",
            )

            # Vocab mismatch on lockbox fails fast.
            bad_lb = td / "bad_lockbox.pt"
            torch.save(
                _make_payload([8], ["prose"], valid_vocab=16, seed=4),
                bad_lb,
            )
            with self.assertRaises(ValueError):
                ot.run_recovery(self._base_args(td, calib_lockbox=str(bad_lb)))

            # Missing lockbox file fails fast.
            with self.assertRaises(FileNotFoundError):
                ot.run_recovery(self._base_args(td, calib_lockbox=str(td / "missing.pt")))

            student = _MockQwen35Student(vocab_size=32, hidden_size=8, seed=10)
            lm_head = _make_fake_linear_exl3(8, 32, seed=11)
            exl3_modules = {"lm_head": lm_head, "proj": student.model.proj}
            norm_modules = {"norm": student.model.norm}
            orig_svh = lm_head.svh.detach().clone()

            def _fake_train(*_a, **_kw):
                with torch.no_grad():
                    lm_head.svh.add_(0.25)
                return [{"step": 1, "loss": 0.1, "kl": 0.1, "skipped_nonfinite": False}], {}, []

            sel_calls = {"n": 0}
            lb_calls = {"n": 0}

            def _fake_eval_docs(_st, _em, segs, **_kw):
                is_lb = str(segs[0]["doc_id"]).startswith("lockbox:")
                if is_lb:
                    lb_calls["n"] += 1
                    if lb_calls["n"] == 1:
                        vals = [1.0] * len(segs)
                    else:
                        vals = [0.8 if lockbox_pass else 1.2] * len(segs)
                    return _mock_doc_records(
                        [s["doc_id"] for s in segs],
                        [s["domain"] for s in segs],
                        vals,
                        pooled_p999=0.5,
                    )
                sel_calls["n"] += 1
                vals = [1.0] * len(segs) if sel_calls["n"] == 1 else [0.8] * len(segs)
                return _mock_doc_records(
                    [s["doc_id"] for s in segs],
                    [s["domain"] for s in segs],
                    vals,
                    pooled_p999=0.5,
                )

            eval_calls = {"n": 0}

            def _fake_eval_student(_st, _em, segs, **_kw):
                eval_calls["n"] += 1
                val = 1.0 if eval_calls["n"] == 1 else 0.8
                docs, p999 = _mock_doc_records(
                    [s["doc_id"] for s in segs], [s["domain"] for s in segs], [val] * len(segs)
                )
                return _make_summary_from_docs(docs, pooled_p999=p999)

            export_calls: list[str] = []

            with (
                mock.patch.object(
                    ot,
                    "build_student_27b",
                    return_value=(student, exl3_modules, norm_modules, [], []),
                ),
                mock.patch.object(ot, "train_student_27b", side_effect=_fake_train),
                mock.patch.object(ot, "eval_student_27b", side_effect=_fake_eval_student),
                mock.patch.object(ot, "eval_docs_27b", side_effect=_fake_eval_docs),
                mock.patch.object(
                    ot.export_stock,
                    "export_patched_model",
                    side_effect=lambda _s, out, *_a: export_calls.append(out),
                ),
                mock.patch.object(
                    ot.export_stock,
                    "analyze_exl3",
                    return_value={"resident_gb_excl_mtp_host_embed": 1.0},
                ),
                mock.patch.object(
                    ot.export_stock,
                    "verify_stock_load",
                    return_value={"forward_ok": True, "recurrent_dtype": "float32"},
                ),
                mock.patch.object(
                    accept_gate,
                    "select_winner_then_lockbox",
                    wraps=accept_gate.select_winner_then_lockbox,
                ) as spy_lb,
            ):
                stats = ot.run_recovery(self._base_args(td, calib_lockbox=str(td / "lockbox.pt")))

            self.assertEqual(spy_lb.call_count, 1)
            # Lockbox evaluated once before training and ONCE for the single winning finalist.
            self.assertEqual(lb_calls["n"], 2)
            self.assertEqual(stats["gate"]["gate_mode"], "lockbox_v2")
            self.assertEqual(stats["gate"]["passed"], lockbox_pass)
            self.assertEqual(stats["exported"], lockbox_pass)
            self.assertEqual(len(export_calls), 1 if lockbox_pass else 0)
            if not lockbox_pass:
                self.assertTrue(torch.equal(lm_head.svh.detach(), orig_svh))

    def test_onq_trainer_lockbox_pass_and_reject_and_leakage_and_vocab(self):
        for lockbox_pass in (True, False):
            self._run_onq_trainer_lockbox_case(lockbox_pass)

        # Explicit overlapping doc_ids must be preserved verbatim and caught as leakage.
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            torch.save(_make_payload([8], ["prose"], doc_ids=["tr0"], seed=1), td / "train.pt")
            torch.save(_make_payload([8], ["prose"], doc_ids=["DUP_DOC"], seed=2), td / "eval.pt")
            torch.save(
                _make_payload([8], ["prose"], doc_ids=["DUP_DOC"], seed=3), td / "lockbox.pt"
            )
            student = _MockQwen35Student(vocab_size=32, hidden_size=8, seed=10)
            lm_head = _make_fake_linear_exl3(8, 32, seed=11)
            exl3_modules = {"lm_head": lm_head, "proj": student.model.proj}
            norm_modules = {"norm": student.model.norm}
            with (
                mock.patch.object(
                    ot,
                    "build_student_27b",
                    return_value=(student, exl3_modules, norm_modules, [], []),
                ),
                mock.patch.object(
                    ot,
                    "train_student_27b",
                    return_value=([], {}, []),
                ),
                mock.patch.object(
                    ot,
                    "eval_student_27b",
                    side_effect=lambda _s, _e, segs, **_kw: _make_summary_from_docs(
                        _mock_doc_records(
                            [s["doc_id"] for s in segs], [s["domain"] for s in segs], [1.0]
                        )[0]
                    ),
                ),
                mock.patch.object(
                    ot,
                    "eval_docs_27b",
                    side_effect=lambda _s, _e, segs, **_kw: _mock_doc_records(
                        [s["doc_id"] for s in segs], [s["domain"] for s in segs], [1.0]
                    ),
                ),
            ):
                with self.assertRaisesRegex(ValueError, "disjoint"):
                    ot.run_recovery(self._base_args(td, calib_lockbox=str(td / "lockbox.pt")))

    def test_qwen4_lockbox_reject_restores_and_syncs_routed_svh(self):
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            torch.save(_make_payload([8, 8], ["prose", "code"], seed=1), td / "train.pt")
            torch.save(
                _make_payload([8] * 4, ["prose", "prose", "code", "code"], seed=2), td / "eval.pt"
            )
            torch.save(
                _make_payload([8] * 6, ["prose"] * 3 + ["code"] * 3, seed=3), td / "lockbox.pt"
            )

            student = _MockQwen4Student(vocab_size=32, hidden_size=8, with_moe=True, seed=7)
            lm_head = _make_fake_linear_exl3(8, 32, seed=8)
            bank = student.model.experts
            exl3_modules = {"lm_head": lm_head, "proj": student.model.proj}
            for i in range(2):
                exl3_modules[f"gate_{i}"] = bank.gates[i]
                exl3_modules[f"up_{i}"] = bank.ups[i]
                exl3_modules[f"down_{i}"] = bank.downs[i]
            norm_modules = {"norm": student.model.norm}
            orig_bank_up = bank.svh_up.detach().clone()

            def _fake_train(*_a, **_kw):
                with torch.no_grad():
                    bank.svh_up.add_(0.5)
                    bank.sync_svh_to_experts()
                return [{"step": 1, "loss": 0.1, "kl": 0.1, "skipped_nonfinite": False}], {}, []

            def _fake_stock_probe(_exl3_dir, ids_path, out_path, _dev):
                ids = torch.load(ids_path, map_location="cpu", weights_only=True)
                torch.save({"ids": ids, "logits": torch.zeros((ids.numel(), 32))}, out_path)

            sel_calls = {"n": 0}
            lb_calls = {"n": 0}

            def _fake_eval_docs(_st, _em, segs, **_kw):
                is_lb = str(segs[0]["doc_id"]).startswith("lockbox:")
                if is_lb:
                    lb_calls["n"] += 1
                    vals = [1.0] * len(segs) if lb_calls["n"] == 1 else [1.3] * len(segs)
                else:
                    sel_calls["n"] += 1
                    vals = [1.0] * len(segs) if sel_calls["n"] == 1 else [0.8] * len(segs)
                return _mock_doc_records(
                    [s["doc_id"] for s in segs], [s["domain"] for s in segs], vals, pooled_p999=0.5
                )

            eval_calls = {"n": 0}

            def _fake_eval_student(_st, _em, segs, **_kw):
                eval_calls["n"] += 1
                val = 1.0 if eval_calls["n"] == 1 else 0.8
                docs, p999 = _mock_doc_records(
                    [s["doc_id"] for s in segs], [s["domain"] for s in segs], [val] * len(segs)
                )
                return _make_summary_from_docs(docs, pooled_p999=p999)

            def _fake_subproc(cmd):
                _fake_stock_probe(cmd[3], cmd[4], cmd[5], cmd[6])
                return 0

            with (
                mock.patch.object(q4.subprocess, "check_call", side_effect=_fake_subproc),
                mock.patch.object(
                    q4,
                    "build_student_qwen4",
                    return_value=(student, exl3_modules, norm_modules, [], []),
                ),
                mock.patch.object(q4, "parity_check_student_qwen4", return_value={"passed": True}),
                mock.patch.object(q4, "train_student_qwen4", side_effect=_fake_train),
                mock.patch.object(q4, "eval_student_qwen4", side_effect=_fake_eval_student),
                mock.patch.object(q4, "eval_docs_qwen4", side_effect=_fake_eval_docs),
                mock.patch.object(
                    q4,
                    "sync_all_routed_svh_from_experts",
                    wraps=q4.sync_all_routed_svh_from_experts,
                ) as spy_sync,
                mock.patch.object(
                    accept_gate,
                    "select_winner_then_lockbox",
                    wraps=accept_gate.select_winner_then_lockbox,
                ) as spy_lb,
            ):
                stats = q4.run_recovery_qwen4(
                    self._base_args(td, calib_lockbox=str(td / "lockbox.pt"))
                )

            self.assertEqual(spy_lb.call_count, 1)
            self.assertEqual(lb_calls["n"], 2)
            self.assertFalse(stats["gate"]["passed"])
            self.assertFalse(stats["exported"])
            self.assertEqual(stats["gate"]["gate_mode"], "lockbox_v2")
            self.assertGreaterEqual(spy_sync.call_count, 1)
            # Packed bank.svh_up must match restored orig_params, NOT trained +0.5 values!
            self.assertTrue(torch.equal(bank.svh_up.detach(), orig_bank_up))


class TestFix3Qwen4TbpttWiring(unittest.TestCase):
    def test_qwen4_tbptt_two_chunk_ple_prefix_and_snapshot_immutability(self):
        torch.manual_seed(17)
        student = _MockQwen4Student(
            vocab_size=64, hidden_size=8, with_ple=True, with_ckpt_block=True, seed=17
        )
        lm_head = _make_fake_linear_exl3(8, 64, seed=18)
        exl3_modules = {"lm_head": lm_head, "proj": student.model.proj}
        norm_modules = {"norm": student.model.norm}
        ids = torch.tensor([10, 11, 12, 13, 14, 15, 16, 17], dtype=torch.long)
        logits = torch.randn(8, 64)
        lp = torch.log_softmax(logits, dim=-1)
        top_lp, top_i = torch.topk(lp, k=4, dim=-1)
        tail = (1.0 - top_lp.exp().sum(dim=-1)).clamp_min(1e-6)
        seg = {
            "input_ids": ids,
            "idx": top_i.long(),
            "logp": top_lp.float(),
            "tail": tail.float(),
            "gen_mask": torch.ones(8, dtype=torch.bool),
            "domain": "prose",
            "source": "s0",
        }
        cfg = q4.RecoverConfig(
            seq_cap=8,
            chunk_len=4,
            lm_head_chunk=4,
            student_topk=4,
            grad_accum=1,
            enable_tbptt=True,
            tbptt_phase_a_steps=0,
            tbptt_long_prefix_every=99,
            device_vram_gb=24.0,
        )
        history, _mid, _saved = q4.train_student_qwen4(
            student,
            exl3_modules,
            norm_modules,
            [lm_head.svh, lm_head.suh_mult, student.model.proj.svh],
            [student.model.norm.weight, student.model.ckpt_block.w],
            cfg,
            [seg],
            steps=1,
            seed=0,
            device="cpu",
            valid_vocab=64,
        )
        self.assertEqual(len(history), 1)
        self.assertFalse(history[0]["skipped_nonfinite"])
        self.assertEqual(history[0]["count"], 8)

        # Verify PLE history: chunk 0 used EOS, chunk 1 used real tokens [12, 13] (no EOS).
        hists = [h[0].tolist() for h in student.model.ng_recorder.recorded_hists]
        self.assertGreaterEqual(len(hists), 3)
        self.assertEqual(hists[0], [q4.NGRAM_EOS, q4.NGRAM_EOS, 10, 11, 12, 13])
        # Last forward (chunk 1 backward + recompute) must start with real tokens [12, 13].
        self.assertEqual(hists[-1], [12, 13, 14, 15, 16, 17])
        self.assertNotIn(q4.NGRAM_EOS, hists[-1])
        # SnapshotHybridCache must have been preserved across gradient checkpointing recompute.
        self.assertIn("SnapshotHybridCache", student.model.ckpt_block.seen_cache_types)
        self.assertIn(4, student.model.ckpt_block.seen_past_lens)
        # Active prefix must be cleaned up after the step.
        self.assertIsNone(student.model.ple_embedding._active_prefix_ids)


class TestFix4EqualPerTokenGradAccum(unittest.TestCase):
    def _build_unequal_segments(self, vocab_size: int = 32, seed: int = 23):
        # Segment A: 50 masked tokens; Segment B: 500 masked tokens.
        payload = _make_payload(
            [50, 500],
            ["prose", "prose"],
            vocab_size=vocab_size,
            topk=4,
            seed=seed,
        )
        segs = ot.slice_segments(payload)
        combined = {
            "input_ids": payload["input_ids"].long(),
            "idx": payload["idx"].long(),
            "logp": payload["logp"].float(),
            "tail": payload["tail"].float(),
            "gen_mask": payload["gen_mask"].bool(),
        }
        return segs[0], segs[1], combined

    def _capture_step_grads(self, run_fn, watched_params: dict[str, torch.nn.Parameter]):
        captured: dict[str, torch.Tensor] = {}

        def _spy_clip(params, max_norm, *args, **kwargs):
            _ = (params, max_norm, args, kwargs)
            for name, p in watched_params.items():
                if p.grad is not None:
                    captured[name] = p.grad.detach().clone()
            return torch.tensor(0.0)

        with mock.patch("torch.nn.utils.clip_grad_norm_", side_effect=_spy_clip):
            history, _m, _s = run_fn()
        return captured, history[0]

    def test_27b_and_qwen4_unequal_grad_accum_exact_token_weighting(self):
        seg_a, seg_b, combined = self._build_unequal_segments(vocab_size=32, seed=23)

        # --- 27B ---
        student_27_ref = _MockQwen35Student(vocab_size=32, hidden_size=8, seed=101)
        lm_27_ref = _make_fake_linear_exl3(8, 32, seed=102)
        h_ref = ot.hidden_from_ids(student_27_ref, combined["input_ids"], device="cpu")
        m_ref: dict = {}
        loss_ref = ot.chunked_lm_head_dynamic_kl(
            h_ref,
            lm_27_ref.unit_layer,
            lm_27_ref.svh,
            combined["idx"],
            combined["logp"],
            combined["tail"],
            combined["gen_mask"],
            chunk_size=128,
            student_topk=4,
            loss_scale=1.0,
            metrics=m_ref,
            suh_mult=lm_27_ref.suh_mult,
            valid_vocab=32,
        )
        loss_ref.backward()
        ref_27 = {
            "lm_svh": lm_27_ref.svh.grad.detach().clone(),
            "lm_suh": lm_27_ref.suh_mult.grad.detach().clone(),
            "proj_svh": student_27_ref.model.proj.svh.grad.detach().clone(),
            "norm_w": student_27_ref.model.norm.weight.grad.detach().clone(),
        }

        student_27 = _MockQwen35Student(vocab_size=32, hidden_size=8, seed=101)
        lm_27 = _make_fake_linear_exl3(8, 32, seed=102)
        exl3_27 = {"lm_head": lm_27, "proj": student_27.model.proj}
        norm_27 = {"norm": student_27.model.norm}
        cfg_27 = ot.RecoverConfig(
            seq_cap=600, chunk_len=600, grad_accum=2, lm_head_chunk=128, student_topk=4
        )
        draw_seq = iter([seg_a, seg_b])
        with mock.patch.object(ot.BalancedSampler, "next", side_effect=lambda: next(draw_seq)):
            got_27, rec_27 = self._capture_step_grads(
                lambda: ot.train_student_27b(
                    student_27,
                    exl3_27,
                    norm_27,
                    cfg_27,
                    [seg_a, seg_b],
                    steps=1,
                    device="cpu",
                    valid_vocab=32,
                ),
                {
                    "lm_svh": lm_27.svh,
                    "lm_suh": lm_27.suh_mult,
                    "proj_svh": student_27.model.proj.svh,
                    "norm_w": student_27.model.norm.weight,
                },
            )
        self.assertEqual(rec_27["count"], 550)
        self.assertAlmostEqual(rec_27["loss"], m_ref["loss_mean"], places=5)
        self.assertAlmostEqual(rec_27["kl"], m_ref["kl_mean"], places=5)
        for k in ref_27:
            diff = float((got_27[k] - ref_27[k]).abs().max().item())
            self.assertLess(diff, 1e-5, f"27B grad mismatch for {k}: max_diff={diff}")

        # Sanity: prove unequal naive average (grad_A + grad_B)/2 would differ sharply from 550-token ref.
        student_naive = _MockQwen35Student(vocab_size=32, hidden_size=8, seed=101)
        lm_naive = _make_fake_linear_exl3(8, 32, seed=102)
        for sg in (seg_a, seg_b):
            hn = ot.hidden_from_ids(student_naive, sg["input_ids"], device="cpu")
            ln = ot.chunked_lm_head_dynamic_kl(
                hn,
                lm_naive.unit_layer,
                lm_naive.svh,
                sg["idx"],
                sg["logp"],
                sg["tail"],
                sg["gen_mask"],
                chunk_size=128,
                student_topk=4,
                loss_scale=0.5,
                suh_mult=lm_naive.suh_mult,
                valid_vocab=32,
            )
            ln.backward()
        naive_diff = float((lm_naive.svh.grad - ref_27["lm_svh"]).abs().max().item())
        self.assertGreater(naive_diff, 1e-3)

        # --- Qwen4 ---
        student_q4_ref = _MockQwen4Student(vocab_size=32, hidden_size=8, seed=201)
        lm_q4_ref = _make_fake_linear_exl3(8, 32, seed=202)
        hq_ref = q4.hidden_from_ids_qwen4(student_q4_ref, combined["input_ids"], device="cpu")
        mq_ref: dict = {}
        lq_ref = q4.chunked_lm_head_dynamic_kl(
            hq_ref,
            lm_q4_ref.unit_layer,
            lm_q4_ref.svh,
            combined["idx"],
            combined["logp"],
            combined["tail"],
            combined["gen_mask"],
            chunk_size=128,
            student_topk=4,
            loss_scale=1.0,
            metrics=mq_ref,
            suh_mult=lm_q4_ref.suh_mult,
            valid_vocab=32,
        )
        lq_ref.backward()
        ref_q4 = {
            "lm_svh": lm_q4_ref.svh.grad.detach().clone(),
            "lm_suh": lm_q4_ref.suh_mult.grad.detach().clone(),
            "proj_svh": student_q4_ref.model.proj.svh.grad.detach().clone(),
            "norm_w": student_q4_ref.model.norm.weight.grad.detach().clone(),
        }

        student_q4 = _MockQwen4Student(vocab_size=32, hidden_size=8, seed=201)
        lm_q4 = _make_fake_linear_exl3(8, 32, seed=202)
        exl3_q4 = {"lm_head": lm_q4, "proj": student_q4.model.proj}
        norm_q4 = {"norm": student_q4.model.norm}
        cfg_q4 = q4.RecoverConfig(
            seq_cap=600, chunk_len=600, grad_accum=2, lm_head_chunk=128, student_topk=4
        )
        draw_seq_q4 = iter([seg_a, seg_b])
        with mock.patch.object(q4.BalancedSampler, "next", side_effect=lambda: next(draw_seq_q4)):
            got_q4, rec_q4 = self._capture_step_grads(
                lambda: q4.train_student_qwen4(
                    student_q4,
                    exl3_q4,
                    norm_q4,
                    [lm_q4.svh, lm_q4.suh_mult, student_q4.model.proj.svh],
                    [student_q4.model.norm.weight],
                    cfg_q4,
                    [seg_a, seg_b],
                    steps=1,
                    device="cpu",
                    valid_vocab=32,
                ),
                {
                    "lm_svh": lm_q4.svh,
                    "lm_suh": lm_q4.suh_mult,
                    "proj_svh": student_q4.model.proj.svh,
                    "norm_w": student_q4.model.norm.weight,
                },
            )
        self.assertEqual(rec_q4["count"], 550)
        self.assertAlmostEqual(rec_q4["loss"], mq_ref["loss_mean"], places=5)
        self.assertAlmostEqual(rec_q4["kl"], mq_ref["kl_mean"], places=5)
        for k in ref_q4:
            diff = float((got_q4[k] - ref_q4[k]).abs().max().item())
            self.assertLess(diff, 1e-5, f"Qwen4 grad mismatch for {k}: max_diff={diff}")


class TestFix5AtomicNanGuardAndGateRestore(unittest.TestCase):
    def test_atomic_nan_guard_skips_dense_and_all_expert_steps(self):
        student = _MockQwen4Student(
            vocab_size=32, hidden_size=8, with_moe=True, freeze_experts=False, seed=31
        )
        lm_head = _make_fake_linear_exl3(8, 32, seed=32)
        bank = student.model.experts
        exl3_modules = {"lm_head": lm_head, "proj": student.model.proj}
        norm_modules = {"norm": student.model.norm}
        seg = ot.slice_segments(_make_payload([16], ["prose"], vocab_size=32, topk=4, seed=33))[0]

        dense_svh_params = [lm_head.svh, lm_head.suh_mult, student.model.proj.svh]
        dense_norm_params = [student.model.norm.weight]
        before_dense = [p.detach().clone() for p in dense_svh_params + dense_norm_params]
        before_bank = {
            "gate": bank.svh_gate.detach().clone(),
            "up": bank.svh_up.detach().clone(),
            "down": bank.svh_down.detach().clone(),
        }
        before_per_exp = [m.svh.detach().clone() for m in bank.ups]

        # Inject NaN on active expert 0's svh_up gradient via backward hook.
        def _inject_nan(grad: torch.Tensor) -> torch.Tensor:
            out = grad.clone()
            out[0, 0] = float("nan")
            return out

        handle = bank.svh_up.register_hook(_inject_nan)
        try:
            cfg = q4.RecoverConfig(
                seq_cap=32, chunk_len=32, grad_accum=1, lm_head_chunk=8, student_topk=4
            )
            history, _m, _s = q4.train_student_qwen4(
                student,
                exl3_modules,
                norm_modules,
                dense_svh_params,
                dense_norm_params,
                cfg,
                [seg],
                steps=1,
                device="cpu",
                valid_vocab=32,
                lr_expert_svh=1e-3,
                expert_min_hits=1,
            )
        finally:
            handle.remove()

        self.assertTrue(history[0]["skipped_nonfinite"])
        self.assertEqual(history[0]["skipped_nonfinite_steps"], 1)
        self.assertEqual(history[0]["active_routed_experts"], 0)
        for p, orig in zip(dense_svh_params + dense_norm_params, before_dense, strict=True):
            self.assertTrue(torch.equal(p.detach(), orig))
        self.assertTrue(torch.equal(bank.svh_gate.detach(), before_bank["gate"]))
        self.assertTrue(torch.equal(bank.svh_up.detach(), before_bank["up"]))
        self.assertTrue(torch.equal(bank.svh_down.detach(), before_bank["down"]))
        for m, orig in zip(bank.ups, before_per_exp, strict=True):
            self.assertTrue(torch.equal(m.svh.detach(), orig))

    def test_qwen4_strict_gate_reject_calls_sync_from_experts(self):
        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            torch.save(_make_payload([8], ["prose"], seed=1), td / "train.pt")
            torch.save(_make_payload([8], ["prose"], seed=2), td / "eval.pt")

            student = _MockQwen4Student(vocab_size=32, hidden_size=8, with_moe=True, seed=7)
            lm_head = _make_fake_linear_exl3(8, 32, seed=8)
            bank = student.model.experts
            exl3_modules = {"lm_head": lm_head, "proj": student.model.proj}
            for i in range(2):
                exl3_modules[f"gate_{i}"] = bank.gates[i]
                exl3_modules[f"up_{i}"] = bank.ups[i]
                exl3_modules[f"down_{i}"] = bank.downs[i]
            norm_modules = {"norm": student.model.norm}
            orig_up = bank.svh_up.detach().clone()

            def _fake_train(*_a, **_kw):
                with torch.no_grad():
                    bank.svh_up.add_(1.0)
                    bank.sync_svh_to_experts()
                return [], {}, []

            def _fake_subproc(cmd):
                ids = torch.load(cmd[4], map_location="cpu", weights_only=True)
                torch.save({"ids": ids, "logits": torch.zeros((ids.numel(), 32))}, cmd[5])
                return 0

            def _fake_eval(_s, _e, segs, **_kw):
                docs, _p = _mock_doc_records(["d0"], ["prose"], [1.0])
                return _make_summary_from_docs(docs)

            args = TestFix2LockboxGateV2Wiring()._base_args(td, calib_lockbox=None)
            with (
                mock.patch.object(q4.subprocess, "check_call", side_effect=_fake_subproc),
                mock.patch.object(
                    q4,
                    "build_student_qwen4",
                    return_value=(student, exl3_modules, norm_modules, [], []),
                ),
                mock.patch.object(q4, "parity_check_student_qwen4", return_value={"passed": True}),
                mock.patch.object(q4, "train_student_qwen4", side_effect=_fake_train),
                mock.patch.object(q4, "eval_student_qwen4", side_effect=_fake_eval),
                mock.patch.object(
                    q4,
                    "sync_all_routed_svh_from_experts",
                    wraps=q4.sync_all_routed_svh_from_experts,
                ) as spy_sync,
            ):
                stats = q4.run_recovery_qwen4(args)

            self.assertFalse(stats["exported"])
            self.assertGreaterEqual(spy_sync.call_count, 1)
            self.assertTrue(torch.equal(bank.svh_up.detach(), orig_up))


class TestFixGCalibBuilderAndPyproject(unittest.TestCase):
    def test_public_source_specs_and_pyproject_optional_datasets(self):
        self.assertIn("wikitext", calib_builder._PUBLIC_SOURCE_SPECS)
        self.assertIn("gsm8k", calib_builder._PUBLIC_SOURCE_SPECS)
        self.assertNotIn("stilldeadcode", calib_builder._PUBLIC_SOURCE_SPECS)

        fake_ds_mod = types.ModuleType("datasets")
        fake_ds_mod.load_dataset = lambda *_a, **_kw: []  # type: ignore[attr-defined]
        with _temp_modules({"datasets": fake_ds_mod}):
            with self.assertRaises(ValueError):
                calib_builder.load_public_sources(["stilldeadcode"])

        pyproject_path = Path(__file__).resolve().parents[2] / "pyproject.toml"
        raw_text = pyproject_path.read_text(encoding="utf-8")
        try:
            import tomllib  # type: ignore[import-not-found]

            data = tomllib.loads(raw_text)
            deps = data["project"]["dependencies"]
            opt_deps = data["project"]["optional-dependencies"]
        except ModuleNotFoundError:
            # Minimal fallback for Python 3.10 without tomllib.
            self.assertIn("optional-dependencies]", raw_text)
            base_section = raw_text.split("[project.optional-dependencies]")[0]
            opt_section = raw_text.split("[project.optional-dependencies]")[1]
            self.assertNotIn("datasets", base_section)
            self.assertIn("datasets", opt_section)
            return

        self.assertFalse(any("datasets" in d.lower() for d in deps))
        all_opt = [d.lower() for group in opt_deps.values() for d in group]
        self.assertTrue(any("datasets" in d for d in all_opt))


if __name__ == "__main__":
    unittest.main()
