"""Canonical adapter interface and role taxonomy.

Canonical roles:
    vocab_out, attn_kv, attn_qo, ssm_in, ssm_gate, ssm_out, mlp_up_gate, mlp_down,
    moe_router, moe_expert, moe_shared, qsa_indexer, ple_proj

Non-quantized / specially placed groups:
    embed (host-RAM BF16), mtp (5-bit floor), vision (6-bit), norm / fp32_guard.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

ROLES = (
    "vocab_out",
    "attn_kv",
    "attn_qo",
    "ssm_in",
    "ssm_gate",
    "ssm_out",
    "mlp_up_gate",
    "mlp_down",
    "moe_router",
    "moe_expert",
    "moe_shared",
    "qsa_indexer",
    "ple_proj",
    "mtp",
    "vision",
)

_EXL3_SUFFIXES = (".trellis", ".suh", ".svh", ".mcg", ".mul1", ".scale", ".bias")


@dataclass
class TensorInfo:
    name: str  # ExLlamaV3-style key (no ".weight")
    shape: tuple[int, ...]
    layer: int | None  # 0..n_layers-1; None for non-trunk
    role: str
    is_embed: bool = False
    is_head: bool = False
    is_mtp: bool = False
    is_vision: bool = False
    fp32_guard: bool = False
    fp16_guard: bool = False
    is_sidecar: bool = False

    @property
    def params(self) -> int:
        n = 1
        for d in self.shape:
            n *= int(d)
        return n

    @property
    def is_quantizable_linear(self) -> bool:
        return (
            len(self.shape) == 2
            and not self.is_embed
            and not self.fp32_guard
            and not self.fp16_guard
            and not self.is_sidecar
            and self.role not in ("norm", "fp32_guard", "fp16_guard", "guard")
        )

    def guard_storage_bytes(self) -> int:
        """Conservative converted storage bytes for a non-quantized tensor (fp16/fp32)."""
        return int(self.params) * (4 if self.fp32_guard else 2)


@dataclass
class ModelSpec:
    family: str
    model_name: str
    n_layers: int
    hidden_size: int
    tensors: list[TensorInfo] = field(default_factory=list)
    config: dict = field(default_factory=dict)

    def by_key(self) -> dict[str, TensorInfo]:
        return {t.name: t for t in self.tensors}

    def quantizable(self) -> list[TensorInfo]:
        return [t for t in self.tensors if t.is_quantizable_linear]

    def embed(self) -> TensorInfo | None:
        for t in self.tensors:
            if t.is_embed:
                return t
        return None

    def head(self) -> TensorInfo | None:
        for t in self.tensors:
            if t.is_head:
                return t
        return None

    def mtp(self) -> list[TensorInfo]:
        return [t for t in self.tensors if t.is_mtp and t.is_quantizable_linear]

    def vision(self) -> list[TensorInfo]:
        return [t for t in self.tensors if t.is_vision and t.is_quantizable_linear]

    def trunk(self) -> list[TensorInfo]:
        return [t for t in self.quantizable() if not (t.is_head or t.is_mtp or t.is_vision)]

    def fp32_guards(self) -> list[TensorInfo]:
        return [t for t in self.tensors if t.fp32_guard]


class FamilyAdapter:
    """Base class: subclasses define key classification + geometry."""

    family = "base"
    prior_filename = ""
    n_layers: int = 0

    def normalize_key(self, key: str) -> str:
        raise NotImplementedError

    def role_of(self, key: str) -> str:
        raise NotImplementedError

    def tensor_family(self, key: str) -> str:
        """Sub-role family used for proxy-error median calibration (default: role)."""
        return self.role_of(key)

    def is_embed_key(self, key: str) -> bool:
        return "embed_tokens" in key

    def is_head_key(self, key: str) -> bool:
        return key == "lm_head" or key.startswith("lm_head.")

    def is_mtp_key(self, key: str) -> bool:
        return key.startswith("mtp.") or ".mtp." in key

    def is_vision_key(self, key: str) -> bool:
        return key.startswith("model.visual.") or key.startswith("visual.")

    def is_fp32_guard_key(self, key: str) -> bool:
        n = key.lower()
        return n.endswith("a_log") or n.endswith("dt_bias")

    def is_norm_key(self, key: str) -> bool:
        n = key.lower()
        return (
            ".norm" in n
            or "norm." in n
            or n.endswith(".norm.weight")
            or n.endswith("_norm")
            or "_norm." in n
            or "layernorm" in n
            or ".norm_" in n
        )

    def layer_of(self, key: str) -> int | None:
        raise NotImplementedError

    def depth_u(self, layer: int | None, is_head: bool = False) -> float:
        if is_head or layer is None:
            return 1.0
        return float(layer) / max(int(self.n_layers) - 1, 1)

    def is_edge_layer(self, layer: int | None, edge_layers: int = 5) -> bool:
        if layer is None:
            return True
        return layer < edge_layers or layer >= int(self.n_layers) - edge_layers

    def detect(self, model_dir: Path, config: dict) -> bool:
        return False

    def spec_from_shapes(
        self, shapes: dict[str, tuple[int, ...]], config: dict, model_name: str = ""
    ) -> ModelSpec:
        raise NotImplementedError

    def load_model_spec(
        self, model_dir: str | Path, allow_geometry_fallback: bool = False
    ) -> ModelSpec:
        from .safetensors_shapes import linear_shapes_from_headers, read_safetensors_shapes

        model_dir = Path(model_dir)
        config = {}
        cfg_path = model_dir / "config.json"
        if cfg_path.exists():
            config = json.loads(cfg_path.read_text(encoding="utf-8"))
        headers = read_safetensors_shapes(model_dir)
        shapes = linear_shapes_from_headers(headers, self)
        if not shapes:
            if allow_geometry_fallback:
                shapes = self.geometry_shapes(config)
            else:
                raise RuntimeError(f"no linear tensors found in safetensors under {model_dir}")
        return self.spec_from_shapes(shapes, config, model_name=model_dir.name)

    def geometry_shapes(self, config: dict) -> dict[str, tuple[int, ...]]:
        raise NotImplementedError

    def expand_stacked_weight(
        self, base: str, shape: tuple[int, ...]
    ) -> dict[str, tuple[int, ...]] | None:
        """Expand an HF stacked tensor (no ``.weight`` or 3-D weight) into ExLlamaV3-style 2-D keys."""
        return None

    def runtime_config(self) -> dict:
        return {
            "gdn_recurrent_dtype": "fp32",
            "attention_kv_quant_bits": [4, 8],
        }


_ADAPTERS: dict[str, FamilyAdapter] = {}


def register_adapter(adapter: FamilyAdapter) -> None:
    _ADAPTERS[adapter.family] = adapter


def get_adapter(model_dir: str | Path | None = None, name: str | None = None) -> FamilyAdapter:
    # ensure built-ins registered
    register_builtin_adapters()
    if name:
        if name not in _ADAPTERS:
            raise KeyError(f"unknown adapter {name!r}; registered: {sorted(_ADAPTERS)}")
        return type(_ADAPTERS[name])()
    if model_dir is None:
        raise ValueError("get_adapter requires model_dir or name")
    p = Path(model_dir)
    config = {}
    cfg_path = p / "config.json"
    if cfg_path.exists():
        config = json.loads(cfg_path.read_text(encoding="utf-8"))
    for a in _ADAPTERS.values():
        if a.detect(p, config):
            return type(a)()
    raise KeyError(f"no adapter detected for {model_dir}")


_BUILTINS_DONE = False


def register_builtin_adapters() -> None:
    global _BUILTINS_DONE
    if _BUILTINS_DONE:
        return
    _BUILTINS_DONE = True
    from .qwen3_hybrid import Qwen3HybridAdapter
    from .qwen4_moe import Qwen4MoeAdapter

    register_adapter(Qwen3HybridAdapter())
    register_adapter(Qwen4MoeAdapter())
