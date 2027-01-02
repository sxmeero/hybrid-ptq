"""Qwen3.5 / Qwen3.8 hybrid (GDN linear-attention + full-attention) adapter.

Supports Qwen3.8-27B (64 layers = 48 GDN + 16 full-attention, hidden 5120,
intermediate 17408, vocab 248320, 1 MTP layer) and smaller Qwen3.5 family models.

Geometry is read from safetensors shapes when available.  ``geometry_shapes`` provides a
config-driven fallback so the allocator can be smoke-solved offline; actual conversions always
use safetensors headers.
"""

from __future__ import annotations

import re
from pathlib import Path

from .base import FamilyAdapter, ModelSpec, SuperTensorGroup, TensorInfo, register_adapter

_LAYER_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.+)$")

# Verified Qwen3.8-27B geometry (matches Phase 3 accounting: 400 linears = 24,353,201,664 params).
_QWEN38_27B = {
    "hidden": 5120,
    "intermediate": 17408,
    "vocab": 248320,
    "n_layers": 64,
    "qkv_out": 10240,  # 2 * hidden
    "z_out": 6144,  # 1.2 * hidden
    "attn_dim": 6144,  # 1.2 * hidden
    "q_out": 12288,  # 2 * attn_dim
    "kv_out": 1024,  # 0.2 * hidden
}

_ROLE_SUFFIX = (
    (".linear_attn.in_proj_qkv", "ssm_in"),
    (".linear_attn.in_proj_z", "ssm_gate"),
    (".linear_attn.out_proj", "ssm_out"),
    (".self_attn.k_proj", "attn_kv"),
    (".self_attn.v_proj", "attn_kv"),
    (".self_attn.q_proj", "attn_qo"),
    (".self_attn.o_proj", "attn_qo"),
    (".mlp.up_proj", "mlp_up_gate"),
    (".mlp.gate_proj", "mlp_up_gate"),
    (".mlp.down_proj", "mlp_down"),
)


class Qwen3HybridAdapter(FamilyAdapter):
    family = "qwen3_hybrid"
    prior_filename = "qwen3_hybrid.json"

    def normalize_key(self, key: str) -> str:
        if (
            key.startswith("model.layers.")
            or key.startswith("model.norm")
            or key.startswith("model.embed_tokens")
        ):
            return "model.language_model." + key[len("model.") :]
        if key.startswith("language_model."):
            return "model." + key
        if key.startswith("model.language_model."):
            return key
        return key

    def layer_of(self, key: str) -> int | None:
        m = _LAYER_RE.match(self.normalize_key(key))
        return int(m.group(1)) if m else None

    def is_embed_key(self, key: str) -> bool:
        return self.normalize_key(key).endswith("embed_tokens")

    def is_head_key(self, key: str) -> bool:
        return key == "lm_head" or key.startswith("lm_head.")

    def is_mtp_key(self, key: str) -> bool:
        return key.startswith("mtp.") or ".mtp." in key

    def is_vision_key(self, key: str) -> bool:
        return key.startswith("model.visual.") or key.startswith("visual.")

    def role_of(self, key: str) -> str:
        k = self.normalize_key(key)
        base = k[: -len(".weight")] if k.endswith(".weight") else k
        if self.is_head_key(k):
            return "vocab_out"
        if self.is_mtp_key(k):
            return "mtp"
        if self.is_vision_key(k):
            return "vision"
        if self.is_embed_key(base):
            return "embed"
        if self.is_fp32_guard_key(base):
            return "fp32_guard"
        # GDN/Mamba scalar decay/gate params are never quantized: in_proj_a/in_proj_b are small
        # [num_v_heads, hidden] projections kept in FP16; conv1d depthwise weights stay FP16.
        if (
            base.endswith((".linear_attn.in_proj_a", ".linear_attn.in_proj_b"))
            or ".linear_attn.conv1d" in base
        ):
            return "fp16_guard"
        for suf, role in _ROLE_SUFFIX:
            if base.endswith(suf):
                return role
        if self.is_norm_key(base):
            return "norm"
        return "other"

    def tensor_family(self, key: str) -> str:
        k = self.normalize_key(key)
        # Strip "model.language_model.layers.<N>." -> family key (e.g. "mlp.up_proj")
        parts = k.split(".")
        for i, p in enumerate(parts):
            if p == "layers" and i + 2 < len(parts):
                return ".".join(parts[i + 2 :])
        return self.role_of(k)

    def is_fp32_guard_key(self, key: str) -> bool:
        n = key.lower()
        return n.endswith("a_log") or n.endswith("dt_bias")

    def detect(self, model_dir: Path, config: dict) -> bool:
        arch = " ".join(config.get("architectures", []) or [])
        mt = str(config.get("model_type", ""))
        if "Qwen3_5" in arch or "qwen3_5" in mt or "qwen3_8" in mt or "Qwen3.8" in arch:
            return True
        text_cfg = config.get("text_config") if isinstance(config.get("text_config"), dict) else {}
        if "qwen3_5" in str(text_cfg.get("model_type", "")):
            return True
        return False

    def runtime_config(self) -> dict:
        return {
            "gdn_recurrent_dtype": "fp32",
            "attention_kv_quant_bits": [4, 8],
            "fp32_guards": ["A_log", "dt_bias"],
            "fp16_guards": ["conv1d", "ssm_norm", "norms", "routers"],
        }

    def super_tensor_groups(
        self, spec: ModelSpec, prior: dict | None = None
    ) -> list[SuperTensorGroup]:
        """Tie attention K/V pairs; keep dense MLP gate/up tying opt-in for 27B exactness."""
        return super().super_tensor_groups(spec, prior)

    def _text_cfg(self, config: dict) -> dict:
        tc = config.get("text_config")
        return tc if isinstance(tc, dict) else config

    def geometry_shapes(self, config: dict) -> dict[str, tuple[int, ...]]:
        if not isinstance(config, dict) or not config:
            raise ValueError(
                "geometry_shapes requires a non-empty Qwen3.5/Qwen3.8 config.json; "
                "use build_qwen38_27b_spec() for offline Qwen3.8-27B solves."
            )
        tc = self._text_cfg(config)
        has_arch_id = bool(
            config.get("architectures") or config.get("model_type") or tc.get("model_type")
        )
        if has_arch_id and not self.detect(Path("."), config):
            raise ValueError(
                "geometry_shapes rejected non-Qwen3.5/Qwen3.8 config "
                f"(architectures={config.get('architectures')!r}, model_type={config.get('model_type')!r})."
            )
        n_layers = int(tc.get("num_hidden_layers", 0) or 0)
        hidden = int(tc.get("hidden_size", 0) or 0)
        if n_layers != _QWEN38_27B["n_layers"] or hidden != _QWEN38_27B["hidden"]:
            raise ValueError(
                f"geometry fallback only implemented for Qwen3.8-27B ({_QWEN38_27B['n_layers']}x"
                f"{_QWEN38_27B['hidden']}); got {n_layers}x{hidden}. Provide real safetensors headers."
            )
        g = _QWEN38_27B
        inter = int(tc.get("intermediate_size", g["intermediate"]) or g["intermediate"])
        vocab = int(tc.get("vocab_size", g["vocab"]) or g["vocab"])
        layer_types = tc.get("layer_types")
        if layer_types and len(layer_types) == n_layers:
            is_full = [str(x) == "full_attention" for x in layer_types]
        else:
            is_full = [((i + 1) % 4 == 0) for i in range(n_layers)]
        num_v_heads = int(tc.get("linear_num_value_heads", 48) or 48)
        v_head_dim = int(tc.get("linear_value_head_dim", 128) or 128)
        conv_k = int(tc.get("linear_conv_kernel_dim", 4) or 4)
        attn_head_dim = int(tc.get("head_dim", 256) or 256)
        shapes: dict[str, tuple[int, ...]] = {}
        pref = "model.language_model.layers"
        for i in range(n_layers):
            if is_full[i]:
                shapes[f"{pref}.{i}.self_attn.q_proj"] = (g["q_out"], hidden)
                shapes[f"{pref}.{i}.self_attn.k_proj"] = (g["kv_out"], hidden)
                shapes[f"{pref}.{i}.self_attn.v_proj"] = (g["kv_out"], hidden)
                shapes[f"{pref}.{i}.self_attn.o_proj"] = (hidden, g["attn_dim"])
                shapes[f"{pref}.{i}.self_attn.q_norm"] = (attn_head_dim,)
                shapes[f"{pref}.{i}.self_attn.k_norm"] = (attn_head_dim,)
            else:
                shapes[f"{pref}.{i}.linear_attn.in_proj_qkv"] = (g["qkv_out"], hidden)
                shapes[f"{pref}.{i}.linear_attn.in_proj_z"] = (g["z_out"], hidden)
                shapes[f"{pref}.{i}.linear_attn.out_proj"] = (hidden, g["z_out"])
                shapes[f"{pref}.{i}.linear_attn.in_proj_a"] = (num_v_heads, hidden)
                shapes[f"{pref}.{i}.linear_attn.in_proj_b"] = (num_v_heads, hidden)
                shapes[f"{pref}.{i}.linear_attn.conv1d"] = (g["qkv_out"], 1, conv_k)
                shapes[f"{pref}.{i}.linear_attn.A_log"] = (num_v_heads,)
                shapes[f"{pref}.{i}.linear_attn.dt_bias"] = (num_v_heads,)
                shapes[f"{pref}.{i}.linear_attn.norm"] = (v_head_dim,)
            shapes[f"{pref}.{i}.mlp.up_proj"] = (inter, hidden)
            shapes[f"{pref}.{i}.mlp.gate_proj"] = (inter, hidden)
            shapes[f"{pref}.{i}.mlp.down_proj"] = (hidden, inter)
            shapes[f"{pref}.{i}.input_layernorm"] = (hidden,)
            shapes[f"{pref}.{i}.post_attention_layernorm"] = (hidden,)
        shapes["model.language_model.norm"] = (hidden,)
        shapes["model.language_model.embed_tokens"] = (vocab, hidden)
        shapes["lm_head"] = (vocab, hidden)
        return shapes

    def spec_from_shapes(
        self, shapes: dict[str, tuple[int, ...]], config: dict, model_name: str = ""
    ) -> ModelSpec:
        tc = self._text_cfg(config)
        tensors: list[TensorInfo] = []
        max_layer = -1
        for raw_key, raw_shape in shapes.items():
            key = self.normalize_key(raw_key)
            shape = tuple(int(x) for x in raw_shape)
            layer = self.layer_of(key)
            if layer is not None:
                max_layer = max(max_layer, layer)
            role = self.role_of(key)
            is_embed = self.is_embed_key(key)
            is_head = self.is_head_key(key)
            is_mtp = self.is_mtp_key(key)
            is_vision = self.is_vision_key(key)
            fp32_guard = self.is_fp32_guard_key(key)
            if self.is_norm_key(key) and len(shape) == 1:
                fp32_guard = False
            fp16_guard = (not fp32_guard) and role in ("fp16_guard", "norm")
            tensors.append(
                TensorInfo(
                    name=key,
                    shape=shape,
                    layer=layer,
                    role=role,
                    is_embed=is_embed,
                    is_head=is_head,
                    is_mtp=is_mtp,
                    is_vision=is_vision,
                    fp32_guard=fp32_guard,
                    fp16_guard=fp16_guard,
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
            model_name=model_name
            or str(tc.get("_name_or_path", "") or config.get("_name_or_path", "")),
            n_layers=n_layers,
            hidden_size=hidden,
            tensors=tensors,
            config=config,
        )


def build_qwen38_27b_spec() -> ModelSpec:
    """Verified Qwen3.8-27B geometry spec (offline solver verification / tests)."""
    adapter = Qwen3HybridAdapter()
    cfg = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "text_config": {
            "model_type": "qwen3_5_text",
            "num_hidden_layers": _QWEN38_27B["n_layers"],
            "hidden_size": _QWEN38_27B["hidden"],
            "vocab_size": _QWEN38_27B["vocab"],
        },
    }
    shapes = adapter.geometry_shapes(cfg)
    spec = adapter.spec_from_shapes(
        shapes,
        cfg,
        model_name="Qwen/Qwen3.8-27B",
    )
    return spec


def exllamav3_cache_kwargs(kv_bits: int | None = None) -> dict:
    """ExLlamaV3 Cache kwargs: FP32 GDN recurrent state ALWAYS; optional attention KV quant.

    Delegates to :func:`hybrid_ptq.core.fp32_state.exllamav3_cache_kwargs` so ``kv_bits``
    (4 or 8) selects the ``CacheLayer_quant`` class (never a string) while keeping GDN
    recurrent state in FP32.
    """
    from ..core.fp32_state import exllamav3_cache_kwargs as _cache_kwargs

    return _cache_kwargs(kv_bits=kv_bits)


register_adapter(Qwen3HybridAdapter())
