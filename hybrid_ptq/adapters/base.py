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


@dataclass(frozen=True)
class SuperTensorGroup:
    """Atomic bitrate-coupled group of trunk linears inside a single DP layer."""

    group_id: str
    members: tuple[str, ...]
    role: str
    layer: int | None
    tie_reason: str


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
    default_uniform_per_layer_roles: tuple[str, ...] = ()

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

    def super_tensor_groups(
        self, spec: ModelSpec, prior: dict | None = None
    ) -> list[SuperTensorGroup]:
        """Group trunk linears into atomic bitrate-coupled SuperTensorGroups.

        Coupling rules:
        - Roles in ``prior["uniform_per_layer_roles"]`` (default:
          ``self.default_uniform_per_layer_roles``) become homogeneous per-layer groups.
          For ``moe_expert``, all ``gate_proj`` + ``up_proj`` share ``K_gu`` (or ``K_up``
          on gateless relu2 MoEs) and all ``down_proj`` share ``K_down``.
        - ``moe_shared`` couples ``gate_proj == up_proj`` per layer.
        - Attention ``self_attn.k_proj`` + ``self_attn.v_proj`` are tied per layer.
        - PLE ``ple.key_proj`` + ``ple.value_proj`` are tied per layer.
        - Dense MLP ``mlp.gate_proj`` + ``mlp.up_proj`` tying is opt-in via
          ``prior.get("tie_dense_mlp_gate_up", False)``.
        """
        if prior is not None and prior.get("uniform_per_layer_roles") is not None:
            uniform_roles = {str(r) for r in prior["uniform_per_layer_roles"]}
        else:
            uniform_roles = set(self.default_uniform_per_layer_roles)
        tie_dense_mlp = bool(prior.get("tie_dense_mlp_gate_up", False)) if prior else False

        by_layer: dict[int | None, list[TensorInfo]] = {}
        for t in spec.trunk():
            by_layer.setdefault(t.layer, []).append(t)

        layer_order = sorted(
            by_layer.keys(),
            key=lambda li: (li is None, -1 if li is None else int(li)),
        )
        groups: list[SuperTensorGroup] = []
        for li in layer_order:
            ltag = "none" if li is None else str(int(li))
            buckets: dict[tuple, dict] = {}
            for t in by_layer[li]:
                name = t.name
                role = t.role
                if role in uniform_roles:
                    if role == "moe_expert":
                        if name.endswith((".gate_proj", ".up_proj")):
                            bkey = ("moe_expert_gu", li)
                            rec = buckets.setdefault(
                                bkey,
                                {
                                    "group_id": f"layer_{ltag}.moe_expert.gate_up",
                                    "role": role,
                                    "layer": li,
                                    "tie_reason": "moe_uniform_gate_up",
                                    "members": [],
                                    "has_gate": False,
                                },
                            )
                            if name.endswith(".gate_proj"):
                                rec["has_gate"] = True
                            rec["members"].append(name)
                        elif name.endswith(".down_proj"):
                            bkey = ("moe_expert_down", li)
                            rec = buckets.setdefault(
                                bkey,
                                {
                                    "group_id": f"layer_{ltag}.moe_expert.down",
                                    "role": role,
                                    "layer": li,
                                    "tie_reason": "moe_uniform_down",
                                    "members": [],
                                },
                            )
                            rec["members"].append(name)
                        else:
                            suf = name.rsplit(".", 1)[-1]
                            bkey = ("uniform_other", li, role, suf)
                            rec = buckets.setdefault(
                                bkey,
                                {
                                    "group_id": f"layer_{ltag}.{role}.{suf}",
                                    "role": role,
                                    "layer": li,
                                    "tie_reason": f"uniform_{role}",
                                    "members": [],
                                },
                            )
                            rec["members"].append(name)
                    else:
                        suf = name.rsplit(".", 1)[-1]
                        bkey = ("uniform_role", li, role, suf)
                        rec = buckets.setdefault(
                            bkey,
                            {
                                "group_id": f"layer_{ltag}.{role}.{suf}",
                                "role": role,
                                "layer": li,
                                "tie_reason": f"uniform_{role}",
                                "members": [],
                            },
                        )
                        rec["members"].append(name)
                elif role == "moe_shared" and name.endswith((".gate_proj", ".up_proj")):
                    stem = name.rsplit(".", 1)[0]
                    bkey = ("moe_shared_gu", li, stem)
                    rec = buckets.setdefault(
                        bkey,
                        {
                            "group_id": f"layer_{ltag}.moe_shared.gate_up",
                            "role": role,
                            "layer": li,
                            "tie_reason": "moe_shared_gate_up",
                            "members": [],
                        },
                    )
                    rec["members"].append(name)
                elif role == "attn_kv" and name.endswith(
                    (".self_attn.k_proj", ".self_attn.v_proj")
                ):
                    stem = name.rsplit(".", 1)[0]
                    bkey = ("attn_kv", li, stem)
                    rec = buckets.setdefault(
                        bkey,
                        {
                            "group_id": f"layer_{ltag}.attn_kv",
                            "role": role,
                            "layer": li,
                            "tie_reason": "attn_kv_pair",
                            "members": [],
                        },
                    )
                    rec["members"].append(name)
                elif role == "ple_proj" and name.endswith((".ple.key_proj", ".ple.value_proj")):
                    stem = name.rsplit(".", 1)[0]
                    bkey = ("ple_kv", li, stem)
                    rec = buckets.setdefault(
                        bkey,
                        {
                            "group_id": f"layer_{ltag}.ple_kv",
                            "role": role,
                            "layer": li,
                            "tie_reason": "ple_kv_pair",
                            "members": [],
                        },
                    )
                    rec["members"].append(name)
                elif (
                    tie_dense_mlp
                    and role == "mlp_up_gate"
                    and name.endswith((".mlp.gate_proj", ".mlp.up_proj"))
                ):
                    stem = name.rsplit(".", 1)[0]
                    bkey = ("dense_mlp_gu", li, stem)
                    rec = buckets.setdefault(
                        bkey,
                        {
                            "group_id": f"layer_{ltag}.mlp.gate_up",
                            "role": role,
                            "layer": li,
                            "tie_reason": "dense_mlp_gate_up",
                            "members": [],
                        },
                    )
                    rec["members"].append(name)
                else:
                    bkey = ("singleton", li, name)
                    buckets[bkey] = {
                        "group_id": name,
                        "role": role,
                        "layer": li,
                        "tie_reason": "singleton",
                        "members": [name],
                    }

            layer_groups: list[SuperTensorGroup] = []
            for rec in buckets.values():
                gid = rec["group_id"]
                reason = rec["tie_reason"]
                if reason == "moe_uniform_gate_up" and not rec.get("has_gate", False):
                    gid = f"layer_{ltag}.moe_expert.up"
                    reason = "moe_uniform_up"
                layer_groups.append(
                    SuperTensorGroup(
                        group_id=gid,
                        members=tuple(sorted(rec["members"])),
                        role=rec["role"],
                        layer=rec["layer"],
                        tie_reason=reason,
                    )
                )
            layer_groups.sort(key=lambda g: g.group_id)
            groups.extend(layer_groups)
        return groups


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
