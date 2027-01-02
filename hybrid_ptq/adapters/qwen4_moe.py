"""Qwen4-35B-A3B MoE / QSA / PLE adapter for stock ExLlamaV3 v1.7.6.

Geometry (verified against the HF checkpoint headers):
  * 40 decoder layers = 30 GatedDeltaNet + 10 QSA full-attention (every 4th layer);
  * hidden 2048, 256 routed experts x (gate/up/down 2048<->512) + 512 shared expert;
  * 4-stream gated-residual hyper-connections at attn/mlp sites plus the final mixer;
  * Layer-2 PLE (``layers.1.ple``) with 20.48B-param hashed n-gram sidecar;
  * 1 MTP layer (full attention + MoE + hyper-connections) and the vision tower.

HF stores routed experts as stacked 3-D tensors (``experts.gate_up_proj`` [E, 2I, H],
``experts.down_proj`` [E, H, I]) without a ``.weight`` suffix.  ExLlamaV3 materializes
3 * E linears per MoE layer; for 40 trunk MoE layers that is 30,720 2-D expert linears.
This adapter expands those shapes for the allocator and gives the compiler an analytic
``.suh``/``.svh`` overhead (``(in_features + out_features) * 2`` bytes per linear) instead
of the flat 165 KB/tensor estimate that overcounts the routed experts by ~4.9 GB.

The PLE n-gram table and its hash metadata are marked ``is_sidecar`` and excluded from
trunk DP/BPW/resident accounting (it is an 8-bit disk/CPU sidecar, ~20.8 GB, 0 B GPU VRAM).
"""

from __future__ import annotations

import re
from pathlib import Path

from .base import FamilyAdapter, ModelSpec, SuperTensorGroup, TensorInfo, register_adapter

_LAYER_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.+)$")
_QWEN4_ARCH_RE = re.compile(r"\bQwen4(?:Moe|Exp|For)")
_QWEN4_MT_RE = re.compile(r"^qwen4(?:_|$)")
_EXPERT_RE = re.compile(
    r"^(?P<prefix>(?:model\.language_model|mtp)\.layers\.\d+\.mlp\.experts)"
    r"\.(?P<kind>gate_up_proj|down_proj)$"
)
_EXPERT_LINEAR_RE = re.compile(
    r"^((?:model\.language_model|mtp)\.layers\.\d+\.mlp)\.experts\.\d+\.(gate_proj|up_proj|down_proj)$"
)

# Verified Qwen/Qwen4-35B-A3B config defaults for offline geometry fallback.
_QWEN4_DEFAULTS = {
    "hidden_size": 2048,
    "num_hidden_layers": 40,
    "vocab_size": 248320,
    "moe_intermediate_size": 512,
    "shared_expert_intermediate_size": 512,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "linear_conv_kernel_dim": 4,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "indexer_n_heads": 4,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 128,
    "hc_count": 4,
    "hc_lowrank": 256,
    "ple_embed_dim": 2048,
    "ple_conv_kernel_size": 4,
    "ngram_size": 3,
    "heads_per_ngram": 8,
    "ple_layer_ids": [2],
    "ngram_vocab_size_base": 10_000_000,
    "make_ngram_vocab_size_divisible_by": 512,
    "split_ngram_parts": 128,
    "mtp_num_hidden_layers": 1,
}


def _next_prime(start: int) -> int:
    def is_prime(v: int) -> bool:
        if v < 2:
            return False
        if v % 2 == 0:
            return v == 2
        d = 3
        while d * d <= v:
            if v % d == 0:
                return False
            d += 2
        return True

    p = max(2, int(start))
    while not is_prime(p):
        p += 1
    return p


class Qwen4MoeAdapter(FamilyAdapter):
    family = "qwen4_moe"
    prior_filename = "qwen4_moe.json"
    default_uniform_per_layer_roles = ("moe_expert",)

    def normalize_key(self, key: str) -> str:
        if (
            key.startswith("model.layers.")
            or key.startswith("model.norm")
            or key.startswith("model.embed_tokens")
        ):
            return "model.language_model." + key[len("model.") :]
        if key.startswith("language_model."):
            return "model." + key
        if key.startswith("visual."):
            return "model." + key
        return key

    def layer_of(self, key: str) -> int | None:
        if self.is_mtp_key(key) or self.is_vision_key(key):
            return None
        m = _LAYER_RE.match(self.normalize_key(key))
        return int(m.group(1)) if m else None

    def is_embed_key(self, key: str) -> bool:
        return self.normalize_key(key).endswith("embed_tokens")

    def is_head_key(self, key: str) -> bool:
        k = self.normalize_key(key)
        return k == "lm_head" or k.startswith("lm_head.")

    def is_mtp_key(self, key: str) -> bool:
        k = self.normalize_key(key)
        return k.startswith("mtp.") or ".mtp." in k

    def is_vision_key(self, key: str) -> bool:
        k = self.normalize_key(key)
        return k.startswith("model.visual.") or k.startswith("visual.")

    def is_fp32_guard_key(self, key: str) -> bool:
        n = key.lower()
        return n.endswith("a_log") or n.endswith("dt_bias")

    def is_norm_key(self, key: str) -> bool:
        n = key.lower()
        return "norm" in n and not self.is_vision_key(key)

    def is_sidecar_key(self, key: str) -> bool:
        from ..core.export_stock import is_ple_sidecar_key

        return is_ple_sidecar_key(self.normalize_key(key))

    def role_of(self, key: str) -> str:
        k = self.normalize_key(key)
        base = k[: -len(".weight")] if k.endswith(".weight") else k
        if self.is_head_key(k):
            return "vocab_out"
        if self.is_mtp_key(k):
            return "mtp"
        if self.is_vision_key(k):
            return "vision"
        if self.is_embed_key(k):
            return "embed"
        if self.is_sidecar_key(k):
            return "ngram_sidecar"
        if self.is_fp32_guard_key(base):
            return "fp32_guard"
        # Routers and hyper-connection projections are explicit FP16 guards.
        if base.endswith(".mlp.gate") or base.endswith(".mlp.shared_expert_gate"):
            return "moe_router"
        if (
            "_hyper_connection" in base
            or base.endswith("hyper_connection_mixer")
            or ".hyper_connection_mixer" in base
        ):
            return "hyper_connection"
        if base.endswith(
            (
                ".linear_attn.in_proj_a",
                ".linear_attn.in_proj_b",
                ".linear_attn.conv1d",
                ".ple.conv1d",
                ".linear_attn.norm",
                ".self_attn.q_norm",
                ".self_attn.k_norm",
                ".self_attn.indexer.q_layernorm",
                ".self_attn.indexer.k_layernorm",
            )
        ):
            return "norm" if self.is_norm_key(base) else "gdn_guard"
        if base.endswith(".self_attn.indexer.index_qk_proj"):
            return "qsa_indexer"
        if base.endswith((".self_attn.k_proj", ".self_attn.v_proj")):
            return "attn_kv"
        if base.endswith((".self_attn.q_proj", ".self_attn.o_proj")):
            return "attn_qo"
        if base.endswith(".linear_attn.in_proj_qkv"):
            return "ssm_in"
        if base.endswith(".linear_attn.in_proj_z"):
            return "ssm_gate"
        if base.endswith(".linear_attn.out_proj"):
            return "ssm_out"
        if (
            _EXPERT_LINEAR_RE.match(base)
            or base.endswith(".mlp.experts.gate_up_proj")
            or base.endswith(".mlp.experts.down_proj")
        ):
            return "moe_expert"
        if ".mlp.shared_expert." in base:
            return "moe_shared"
        if ".ple.key_proj" in base or ".ple.value_proj" in base:
            return "ple_proj"
        if self.is_norm_key(base):
            return "norm"
        return "other"

    def is_fp16_guard_key(self, key: str) -> bool:
        r = self.role_of(key)
        if r in ("fp32_guard", "norm", "fp16_guard", "moe_router", "hyper_connection", "gdn_guard"):
            return True
        # Unknown 2-D trunk tensors must never silently enter the quantizable pool.
        return False

    def tensor_family(self, key: str) -> str:
        k = self.normalize_key(key)
        m = _LAYER_RE.match(k)
        if m:
            suffix = m.group(2)
            suffix = re.sub(r"\.experts\.\d+\.", ".experts.{E}.", suffix)
            return suffix
        if k.startswith("mtp.layers."):
            suffix = re.sub(r"^mtp\.layers\.\d+\.", "mtp.layers.N.", k)
            return re.sub(r"\.experts\.\d+\.", ".experts.{E}.", suffix)
        return self.role_of(k)

    def detect(self, model_dir: Path, config: dict) -> bool:
        arch = " ".join(config.get("architectures", []) or [])
        mt = str(config.get("model_type", "")).lower()
        if _QWEN4_MT_RE.search(mt) or _QWEN4_ARCH_RE.search(arch):
            return True
        tc = config.get("text_config") if isinstance(config.get("text_config"), dict) else {}
        if _QWEN4_MT_RE.search(str(tc.get("model_type", "")).lower()):
            return True
        return False

    def runtime_config(self) -> dict:
        return {
            "gdn_recurrent_dtype": "fp32",
            "recurrent_dtype": "torch.float",
            "attention_kv_quant_bits": [4, 8],
            "fp32_guards": ["A_log", "dt_bias"],
            "fp16_guards": [
                "routers",
                "mlp.gate",
                "shared_expert_gate",
                "*_hyper_connection",
                "hyper_connection_mixer*",
                "norms",
                "conv1d",
                "linear_attn.in_proj_a/b",
            ],
            "ngram_sidecar": {
                "bits": 8,
                "layer_ids": [2],
                "params": 20_480_458_752,
                "resident_bytes": 0,
                "excluded_from": ["resident_vram", "trunk_bpw", "global_dp"],
            },
            "head_bits_min": 6.0,
            "mtp_bits": 5.0,
            "vision_bits": 6.0,
            "qsa_indexer_bits": [6.0, 8.0],
            "shared_expert_bits": [4.0, 6.0],
            "ple_proj_bits": [4.0, 6.0],
        }

    def super_tensor_groups(
        self, spec: ModelSpec, prior: dict | None = None
    ) -> list[SuperTensorGroup]:
        """Group routed MoE experts per layer (K_gu, K_down), couple shared gate/up, tie K/V & PLE."""
        return super().super_tensor_groups(spec, prior)

    def expand_stacked_weight(
        self, base: str, shape: tuple[int, ...]
    ) -> dict[str, tuple[int, ...]] | None:
        base = self.normalize_key(base)
        if base.endswith(".weight"):
            base = base[: -len(".weight")]
        m = _EXPERT_RE.match(base)
        if not m:
            return None
        if len(shape) != 3:
            raise ValueError(f"{base}: expected stacked 3-D expert tensor, got {shape}")
        prefix = m.group("prefix")
        kind = m.group("kind")
        e = int(shape[0])
        if kind == "gate_up_proj":
            if int(shape[1]) % 2:
                raise ValueError(f"{base}: gate_up_proj second dim must be even, got {shape}")
            inter = int(shape[1]) // 2
            hidden = int(shape[2])
            out: dict[str, tuple[int, ...]] = {}
            for i in range(e):
                out[f"{prefix}.{i}.gate_proj"] = (inter, hidden)
                out[f"{prefix}.{i}.up_proj"] = (inter, hidden)
            return out
        if kind == "down_proj":
            hidden, inter = int(shape[1]), int(shape[2])
            return {f"{prefix}.{i}.down_proj": (hidden, inter) for i in range(e)}
        return None

    def _text_cfg(self, config: dict) -> dict:
        tc = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
        return tc if isinstance(tc, dict) else {}

    def _cfg(self, tc: dict, key: str):
        if key in tc and tc[key] is not None:
            return tc[key]
        return _QWEN4_DEFAULTS[key]

    def ple_layer_indices(self, config: dict | None = None) -> list[int]:
        """Resolve 0-indexed PLE layer indices from HF 1-indexed ``ple_layer_ids``."""
        raw_ids = None
        if isinstance(config, dict):
            if config.get("ple_layer_ids") is not None:
                raw_ids = config.get("ple_layer_ids")
            else:
                for sub_key in ("text_config", "llm_config"):
                    sub = config.get(sub_key)
                    if isinstance(sub, dict) and sub.get("ple_layer_ids") is not None:
                        raw_ids = sub.get("ple_layer_ids")
                        break
        if raw_ids is None:
            raw_ids = _QWEN4_DEFAULTS["ple_layer_ids"]
        if not isinstance(raw_ids, (list, tuple)) or len(raw_ids) == 0:
            raise ValueError(
                f"ple_layer_ids must be a non-empty list of 1-indexed ints, got {raw_ids!r}"
            )
        indices: list[int] = []
        for entry in raw_ids:
            if isinstance(entry, bool):
                raise ValueError(f"invalid boolean entry in ple_layer_ids: {entry!r}")
            if isinstance(entry, float) and not entry.is_integer():
                raise ValueError(f"non-integer entry in ple_layer_ids: {entry!r}")
            try:
                one_idx = int(entry)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid entry in ple_layer_ids: {entry!r}") from exc
            zero_idx = one_idx - 1
            if zero_idx < 0:
                raise ValueError(f"ple_layer_ids entries must be >= 1 (1-indexed), got {entry!r}")
            indices.append(zero_idx)
        return indices

    def ple_layer_idx(self, config: dict | None = None) -> int:
        """Resolve the primary 0-indexed PLE layer index (HF ``[2]`` -> checkpoint layer ``1``)."""
        return self.ple_layer_indices(config)[0]

    def ple_ngram_prefix(self, config: dict | None = None) -> str:
        """Return the checkpoint prefix for the primary PLE n-gram embedding table."""
        return (
            f"model.language_model.layers.{self.ple_layer_idx(config)}"
            ".ple.ple_embedding.ngram_embedding"
        )

    def geometry_shapes(self, config: dict) -> dict[str, tuple[int, ...]]:
        if not isinstance(config, dict) or not config:
            raise ValueError(
                "geometry_shapes requires a non-empty Qwen4 config.json; "
                "use build_qwen4_35b_spec() for offline Qwen4-35B-A3B solves."
            )
        if not self.detect(Path("."), config):
            raise ValueError(
                "geometry_shapes rejected non-Qwen4 config "
                f"(architectures={config.get('architectures')!r}, model_type={config.get('model_type')!r})."
            )
        tc = self._text_cfg(config)
        g = {k: self._cfg(tc, k) for k in _QWEN4_DEFAULTS}
        n_layers = int(g["num_hidden_layers"])
        hidden = int(g["hidden_size"])
        vocab = int(g["vocab_size"])
        moe_i = int(g["moe_intermediate_size"])
        shared_i = int(g["shared_expert_intermediate_size"])
        n_experts = int(g["num_experts"])
        layer_types = tc.get("layer_types")
        if not layer_types or len(layer_types) != n_layers:
            layer_types = [
                "full_attention" if (i + 1) % 4 == 0 else "linear_attention"
                for i in range(n_layers)
            ]
        layer_types = [
            "full_attention" if str(x) == "indexed_attention" else str(x) for x in layer_types
        ]
        hc = int(g["hc_count"])
        hc_hidden = hc * hidden
        hc_rank = int(g["hc_lowrank"])

        shapes: dict[str, tuple[int, ...]] = {}
        pref = "model.language_model.layers"
        shapes["model.language_model.embed_tokens"] = (vocab, hidden)
        shapes["lm_head"] = (vocab, hidden)

        def add_hc(prefix: str, site: bool = True, combine: bool = True):
            shapes[f"{prefix}.hc_norm.weight"] = (hc_hidden,)
            shapes[f"{prefix}.input_mix_weight_down.weight"] = (hc_rank, hc_hidden)
            shapes[f"{prefix}.input_mix_weight_up.weight"] = (hc_hidden, hc_rank)
            if site or combine:
                shapes[f"{prefix}.block_inject_weight.weight"] = (hc, hc_hidden)

        def add_attention(prefix: str):
            attn_dim = int(g["num_attention_heads"]) * int(g["head_dim"])
            q_out = 2 * attn_dim  # Qwen4 QSA q_proj interleaves query + output gate
            kv_out = int(g["num_key_value_heads"]) * int(g["head_dim"])
            shapes[f"{prefix}.q_proj.weight"] = (q_out, hidden)
            shapes[f"{prefix}.k_proj.weight"] = (kv_out, hidden)
            shapes[f"{prefix}.v_proj.weight"] = (kv_out, hidden)
            shapes[f"{prefix}.o_proj.weight"] = (hidden, attn_dim)
            shapes[f"{prefix}.q_norm.weight"] = (int(g["head_dim"]),)
            shapes[f"{prefix}.k_norm.weight"] = (int(g["head_dim"]),)
            idx_out = (int(g["indexer_n_heads"]) + int(g["indexer_kv_heads"])) * int(
                g["indexer_head_dim"]
            )
            shapes[f"{prefix}.indexer.index_qk_proj.weight"] = (idx_out, hidden)
            shapes[f"{prefix}.indexer.q_layernorm.weight"] = (int(g["indexer_head_dim"]),)
            shapes[f"{prefix}.indexer.k_layernorm.weight"] = (int(g["indexer_head_dim"]),)

        def add_gdn(prefix: str):
            kd = int(g["linear_num_key_heads"]) * int(g["linear_key_head_dim"])
            vd = int(g["linear_num_value_heads"]) * int(g["linear_value_head_dim"])
            qkv = 2 * kd + vd
            shapes[f"{prefix}.in_proj_qkv.weight"] = (qkv, hidden)
            shapes[f"{prefix}.in_proj_z.weight"] = (vd, hidden)
            shapes[f"{prefix}.in_proj_a.weight"] = (int(g["linear_num_value_heads"]), hidden)
            shapes[f"{prefix}.in_proj_b.weight"] = (int(g["linear_num_value_heads"]), hidden)
            shapes[f"{prefix}.out_proj.weight"] = (hidden, vd)
            shapes[f"{prefix}.conv1d.weight"] = (qkv, 1, int(g["linear_conv_kernel_dim"]))
            shapes[f"{prefix}.A_log"] = (int(g["linear_num_value_heads"]),)
            shapes[f"{prefix}.dt_bias"] = (int(g["linear_num_value_heads"]),)
            shapes[f"{prefix}.norm.weight"] = (int(g["linear_value_head_dim"]),)

        def add_moe(prefix: str):
            for e in range(n_experts):
                shapes[f"{prefix}.experts.{e}.gate_proj"] = (moe_i, hidden)
                shapes[f"{prefix}.experts.{e}.up_proj"] = (moe_i, hidden)
                shapes[f"{prefix}.experts.{e}.down_proj"] = (hidden, moe_i)
            shapes[f"{prefix}.gate.weight"] = (n_experts, hidden)
            shapes[f"{prefix}.shared_expert_gate.weight"] = (1, hidden)
            shapes[f"{prefix}.shared_expert.gate_proj.weight"] = (shared_i, hidden)
            shapes[f"{prefix}.shared_expert.up_proj.weight"] = (shared_i, hidden)
            shapes[f"{prefix}.shared_expert.down_proj.weight"] = (hidden, shared_i)

        ple_indices = set(self.ple_layer_indices(tc))
        for li in range(n_layers):
            if li in ple_indices:
                p = f"{pref}.{li}.ple"
                shapes[f"{p}.key_proj.weight"] = (hc_hidden, int(g["ple_embed_dim"]))
                shapes[f"{p}.value_proj.weight"] = (hidden, int(g["ple_embed_dim"]))
                shapes[f"{p}.conv1d.weight"] = (hc_hidden, 1, int(g["ple_conv_kernel_size"]))
                shapes[f"{p}.norm_key.weight"] = (hc_hidden,)
                shapes[f"{p}.norm_query.weight"] = (hc_hidden,)
                shapes[f"{p}.norm_conv.weight"] = (hc_hidden,)
                num_heads = (int(g["ngram_size"]) - 1) * int(g["heads_per_ngram"])
                head_dim = int(g["ple_embed_dim"]) // num_heads
                primes = []
                p_cursor = int(g["ngram_vocab_size_base"]) - 1
                for _h in range(num_heads):
                    p_cursor = _next_prime(p_cursor + 1)
                    primes.append(p_cursor)
                total = sum(primes)
                div = int(g["make_ngram_vocab_size_divisible_by"])
                padded = ((total + div - 1) // div) * div
                parts = int(g["split_ngram_parts"])
                rows_per_shard = padded // parts
                shape_prefix = f"{p}.ple_embedding.ngram_embedding"
                for s in range(parts):
                    shapes[f"{shape_prefix}.shard_{s}.weight"] = (rows_per_shard, head_dim)
                shapes[f"{p}.ple_embedding.layer_multipliers"] = (int(g["ngram_size"]),)
                shapes[f"{p}.ple_embedding.ngram_heads_offsets"] = (num_heads,)
                shapes[f"{p}.ple_embedding.ngram_heads_vocab_sizes"] = (num_heads,)
            add_hc(f"{pref}.{li}.attn_hyper_connection")
            add_hc(f"{pref}.{li}.mlp_hyper_connection")
            if layer_types[li] == "linear_attention":
                add_gdn(f"{pref}.{li}.linear_attn")
            else:
                add_attention(f"{pref}.{li}.self_attn")
            add_moe(f"{pref}.{li}.mlp")

        add_hc("model.language_model.hyper_connection_mixer", site=False, combine=False)

        # MTP head (1 full-attention MoE layer + input combine + mixer by default).
        mtp_cfg = config.get("mtp") if isinstance(config.get("mtp"), dict) else {}
        n_mtp = int(
            tc.get(
                "mtp_num_hidden_layers",
                mtp_cfg.get("num_hidden_layers", g["mtp_num_hidden_layers"]),
            )
            or 0
        )
        if n_mtp:
            mtp_types = mtp_cfg.get("layer_types") or ["full_attention"] * n_mtp
            shapes["mtp.fc_embedding.weight"] = (hidden, hidden)
            shapes["mtp.fc_hidden.weight"] = (hidden, hidden)
            shapes["mtp.pre_fc_norm_embedding.weight"] = (hidden,)
            shapes["mtp.pre_fc_norm_hidden.weight"] = (hc_hidden,)
            add_hc("mtp.hyper_connection_mixer", site=False, combine=False)
            for mi in range(n_mtp):
                shapes[f"mtp.layers.{mi}.attn_hyper_connection.hc_norm.weight"] = (hc_hidden,)
                shapes[f"mtp.layers.{mi}.attn_hyper_connection.input_mix_weight_down.weight"] = (
                    hc_rank,
                    hc_hidden,
                )
                shapes[f"mtp.layers.{mi}.attn_hyper_connection.input_mix_weight_up.weight"] = (
                    hc_hidden,
                    hc_rank,
                )
                shapes[f"mtp.layers.{mi}.attn_hyper_connection.block_inject_weight.weight"] = (
                    hc,
                    hc_hidden,
                )
                shapes[f"mtp.layers.{mi}.mlp_hyper_connection.hc_norm.weight"] = (hc_hidden,)
                shapes[f"mtp.layers.{mi}.mlp_hyper_connection.input_mix_weight_down.weight"] = (
                    hc_rank,
                    hc_hidden,
                )
                shapes[f"mtp.layers.{mi}.mlp_hyper_connection.input_mix_weight_up.weight"] = (
                    hc_hidden,
                    hc_rank,
                )
                shapes[f"mtp.layers.{mi}.mlp_hyper_connection.block_inject_weight.weight"] = (
                    hc,
                    hc_hidden,
                )
                if str(mtp_types[mi]) == "full_attention":
                    add_attention(f"mtp.layers.{mi}.self_attn")
                else:
                    add_gdn(f"mtp.layers.{mi}.linear_attn")
                add_moe(f"mtp.layers.{mi}.mlp")

        # Vision tower (Qwen3.5-style; 6-bit offloaded at conversion, excluded from text resident).
        v = config.get("vision_config") if isinstance(config.get("vision_config"), dict) else {}
        depth = int(v.get("depth", 27))
        vh = int(v.get("hidden_size", 1152))
        vi = int(v.get("intermediate_size", 4304))
        out_h = int(v.get("out_hidden_size", hidden))
        merge_in = int(v.get("spatial_merge_size", 2)) * int(v.get("spatial_merge_size", 2)) * vh
        for bi in range(depth):
            p = f"model.visual.blocks.{bi}"
            shapes[f"{p}.attn.qkv.weight"] = (3 * vh, vh)
            shapes[f"{p}.attn.qkv.bias"] = (3 * vh,)
            shapes[f"{p}.attn.proj.weight"] = (vh, vh)
            shapes[f"{p}.attn.proj.bias"] = (vh,)
            shapes[f"{p}.mlp.linear_fc1.weight"] = (vi, vh)
            shapes[f"{p}.mlp.linear_fc1.bias"] = (vi,)
            shapes[f"{p}.mlp.linear_fc2.weight"] = (vh, vi)
            shapes[f"{p}.mlp.linear_fc2.bias"] = (vh,)
            shapes[f"{p}.norm1.weight"] = (vh,)
            shapes[f"{p}.norm1.bias"] = (vh,)
            shapes[f"{p}.norm2.weight"] = (vh,)
            shapes[f"{p}.norm2.bias"] = (vh,)
        shapes["model.visual.merger.norm.weight"] = (vh,)
        shapes["model.visual.merger.norm.bias"] = (vh,)
        shapes["model.visual.merger.linear_fc1.weight"] = (merge_in, merge_in)
        shapes["model.visual.merger.linear_fc1.bias"] = (merge_in,)
        shapes["model.visual.merger.linear_fc2.weight"] = (out_h, merge_in)
        shapes["model.visual.merger.linear_fc2.bias"] = (out_h,)
        patch = int(v.get("patch_size", 16))
        tp = int(v.get("temporal_patch_size", 2))
        shapes["model.visual.patch_embed.proj.weight"] = (
            vh,
            int(v.get("in_channels", 3)),
            tp,
            patch,
            patch,
        )
        shapes["model.visual.patch_embed.proj.bias"] = (vh,)
        shapes["model.visual.pos_embed.weight"] = (int(v.get("num_position_embeddings", 2304)), vh)
        return shapes

    def spec_from_shapes(
        self, shapes: dict[str, tuple[int, ...]], config: dict, model_name: str = ""
    ) -> ModelSpec:
        tc = self._text_cfg(config)
        expanded: dict[str, tuple[int, ...]] = {}
        for raw_key, raw_shape in shapes.items():
            key = self.normalize_key(raw_key)
            shp = tuple(int(x) for x in raw_shape)
            if len(shp) == 3:
                ex = self.expand_stacked_weight(key, shp)
                if ex:
                    expanded.update(ex)
                    continue
            expanded[key] = shp

        tensors: list[TensorInfo] = []
        max_layer = -1
        for key, shape in expanded.items():
            # HF-style .weight suffixes are already stripped by safetensors_shapes; tolerate direct calls.
            base = key[: -len(".weight")] if key.endswith(".weight") else key
            layer = self.layer_of(base)
            if layer is not None:
                max_layer = max(max_layer, layer)
            role = self.role_of(base)
            is_embed = self.is_embed_key(base)
            is_head = self.is_head_key(base)
            is_mtp = self.is_mtp_key(base)
            is_vision = self.is_vision_key(base)
            is_sidecar = self.is_sidecar_key(base)
            fp32_guard = self.is_fp32_guard_key(base)
            if is_sidecar:
                role = "ngram_sidecar"
            fp16_guard = role in (
                "moe_router",
                "hyper_connection",
                "norm",
                "gdn_guard",
                "fp16_guard",
            )
            if is_mtp:
                # MTP side-model quantization covers only qmap linears; its hyper-connections,
                # routers, norms and scalars stay FP16/FP32 just like the trunk guards.
                mtp_guard = (
                    "_hyper_connection" in base
                    or "hyper_connection_mixer" in base
                    or base.endswith((".mlp.gate", ".mlp.shared_expert_gate"))
                    or self.is_norm_key(base)
                    or self.is_fp32_guard_key(base)
                    or base.endswith(
                        (".linear_attn.conv1d", ".linear_attn.in_proj_a", ".linear_attn.in_proj_b")
                    )
                )
                if mtp_guard:
                    fp16_guard = True
                    if fp32_guard:
                        role = "fp32_guard"
                    elif "_hyper_connection" in base or "hyper_connection_mixer" in base:
                        role = "hyper_connection"
                    elif ".mlp.gate" in base or base.endswith(".shared_expert_gate"):
                        role = "moe_router"
                    else:
                        role = "norm"
            # Unknown 2-D trunk tensors stay FP16 rather than entering DP silently.
            if (
                role == "other"
                and len(shape) == 2
                and not (is_embed or is_head or is_mtp or is_vision)
            ):
                fp16_guard = True
            tensors.append(
                TensorInfo(
                    name=base,
                    shape=shape,
                    layer=None if is_sidecar else layer,
                    role=role,
                    is_embed=is_embed,
                    is_head=is_head,
                    is_mtp=is_mtp,
                    is_vision=is_vision,
                    fp32_guard=fp32_guard,
                    fp16_guard=fp16_guard,
                    is_sidecar=is_sidecar,
                )
            )
        n_layers = int(tc.get("num_hidden_layers", 0) or 0) or (max_layer + 1)
        hidden = int(tc.get("hidden_size", 0) or 0)
        if not hidden:
            for t in tensors:
                if t.is_embed and len(t.shape) == 2:
                    hidden = int(t.shape[1])
                    break
        if n_layers <= 0 or hidden <= 0:
            raise ValueError(f"cannot infer geometry: n_layers={n_layers} hidden={hidden}")
        self.n_layers = n_layers
        return ModelSpec(
            family=self.family,
            model_name=model_name or str(config.get("_name_or_path", "") or ""),
            n_layers=n_layers,
            hidden_size=hidden,
            tensors=tensors,
            config=config,
        )


def build_qwen4_35b_spec() -> ModelSpec:
    """Verified Qwen/Qwen4-35B-A3B geometry spec for offline allocation tests."""
    adapter = Qwen4MoeAdapter()
    cfg = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": {"model_type": "qwen4_moe_text"},
    }
    shapes = adapter.geometry_shapes(cfg)
    return adapter.spec_from_shapes(
        shapes,
        cfg,
        model_name="Qwen/Qwen4-35B-A3B",
    )


register_adapter(Qwen4MoeAdapter())
