"""Global VRAM-aware DP bit allocator for stock EXL3 on hybrid models.

Inputs
------
* Model geometry from an adapter (safetensors auto-shapes preferred; config fallback).
* Portable family prior JSON (role weights, normalized depth curve, decay gamma, floors).
* Optional measured EXL3 proxy errors (``Quantized: <key> bpw: K proxy_err: e`` log lines).

Hard invariants enforced here
-----------------------------
* ``lm_head`` is a layer inside the global DP with a strict ``>= head_bits`` floor (default 6).
* Allowed EXL3 mul1 bitrates: {1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0} (1.5 bpw MoE priors).
* ``token_embd`` is host-RAM BF16 (16 bits) and excluded from the resident VRAM budget.
* MTP locked at ``mtp_bits`` floor (default 5). Vision excluded from text resident accounting.
* Edge layers keep >= edge_min_bits; middle layers absorb fractional bit savings.

Objective
---------
Layered multiple-choice knapsack with depth-compounding predicted error:

    cost_w = eb * (role_w * depth_u * e_w / eb) ** q
    X_l    = sum(cost_w for w in layer l)        (head = layer n_layers)
    P_l    = P_{l-1} * (1 + kappa_l * X_l) + X_l
    minimse P_NL  s.t.  sum(bytes_w) + overhead <= resident_budget
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ALLOWED_BITRATES = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0)
EXL3_INT8_PREFILL_MAX_K = 5
# Empirical EXL3 mul1 trellis MSE distortion curve anchored at 2.5 bpw = 1.0:
# sharper error blowup at 1.5-2.0 bpw and flatter asymptotic tail at 6.0-8.0 bpw vs 4^(-dK).
DEFAULT_TRELLIS_MSE_RATIO: dict[float, float] = {
    1.5: 6.20,
    2.0: 2.35,
    2.5: 1.00,
    3.0: 0.48,
    3.5: 0.245,
    4.0: 0.130,
    5.0: 0.038,
    6.0: 0.0125,
    8.0: 0.0018,
}
PROXY_LINE_RE = re.compile(
    r"Quantized:\s+(?P<key>\S+)\s+bpw:\s+(?P<bpw>[0-9.]+)\s+proxy_err:\s+(?P<err>[0-9.eE+-]+)"
)


def padded_exl3_data_bytes(shape: tuple[int, ...], bits: float) -> int:
    """Exact EXL3 trellis data bytes with 16x16 tile padding for 2-D linear shapes."""
    bf = float(bits)
    if not math.isfinite(bf) or bf <= 0.0:
        raise ValueError(f"bits must be finite and > 0, got {bits!r}")
    if len(shape) != 2:
        params = 1
        for d in shape:
            di = int(d)
            if di < 0:
                raise ValueError(f"shape dimensions must be non-negative, got {shape!r}")
            params *= di
        return int(round(params * bf / 8.0))
    d0, d1 = int(shape[0]), int(shape[1])
    if d0 < 0 or d1 < 0:
        raise ValueError(f"shape dimensions must be non-negative, got {shape!r}")
    p0 = ((d0 + 15) // 16) * 16
    p1 = ((d1 + 15) // 16) * 16
    return int(round(p0 * p1 * bf / 8.0))


def trellis_mse_ratio(bits: float, prior: dict | None = None) -> float:
    """Empirical EXL3 mul1 trellis MSE ratio relative to 2.5 bpw (log-linear interpolation)."""
    bf = float(bits)
    if not math.isfinite(bf) or bf <= 0.0:
        raise ValueError(f"bits must be finite and > 0, got {bits!r}")
    table = DEFAULT_TRELLIS_MSE_RATIO
    if isinstance(prior, dict):
        ppe = prior.get("proxy_error_prior")
        if isinstance(ppe, dict) and ppe.get("trellis_mse_ratio") is not None:
            raw = ppe["trellis_mse_ratio"]
            if not isinstance(raw, dict) or not raw:
                raise ValueError("proxy_error_prior.trellis_mse_ratio must be a non-empty dict")
            table = {}
            for rk, rv in raw.items():
                kf = _check_finite_pos(rk, "proxy_error_prior.trellis_mse_ratio key")
                vf = _check_finite_pos(rv, f"proxy_error_prior.trellis_mse_ratio[{rk!r}]")
                table[kf] = vf
    ks = sorted(table)
    for k in ks:
        if abs(bf - k) <= 1e-9:
            return float(table[k])
    if len(ks) == 1:
        return float(table[ks[0]])
    if bf < ks[0]:
        k0, k1 = ks[0], ks[1]
    elif bf > ks[-1]:
        k0, k1 = ks[-2], ks[-1]
    else:
        k0, k1 = ks[0], ks[1]
        for i in range(len(ks) - 1):
            if ks[i] <= bf <= ks[i + 1]:
                k0, k1 = ks[i], ks[i + 1]
                break
    t = (bf - k0) / (k1 - k0)
    return float(math.exp((1.0 - t) * math.log(table[k0]) + t * math.log(table[k1])))


@dataclass(slots=True)
class TensorOption:
    bits: float
    data_bytes: int
    cost: float


@dataclass(slots=True)
class TensorSpec:
    name: str
    params: int
    role: str
    layer: int | None
    depth_u: float
    options: list[TensorOption]
    is_head: bool = False
    fixed_bits: float | None = None
    shape: tuple[int, ...] | None = None
    group_id: str | None = None

    def data_bytes(self, bits: float) -> int:
        if self.shape is not None and len(self.shape) == 2:
            return padded_exl3_data_bytes(self.shape, bits)
        return int(round(self.params * float(bits) / 8.0))


@dataclass
class LayerSpec:
    index: int
    u: float
    kappa: float
    tensors: list[TensorSpec] = field(default_factory=list)


@dataclass
class AllocResult:
    choices: dict[str, float]
    data_bytes_used: int
    overhead_bytes: int
    predicted_resident_gb: float
    predicted_kld: float
    per_layer_x: dict[int, float]
    budget_resident_bytes: int


def parse_proxy_log(path: str | Path, adapter=None, include_head: bool = False) -> dict[str, dict]:
    """Parse EXL3 conversion log proxy errors: {normalized_key: {k, err}}."""
    out: dict[str, dict] = {}
    for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        m = PROXY_LINE_RE.search(line)
        if not m:
            continue
        key = m.group("key")
        if adapter is not None:
            key = adapter.normalize_key(key)
        is_head = (
            adapter.is_head_key(key)
            if adapter is not None
            else (key == "lm_head" or key.startswith("lm_head."))
        )
        if not key.startswith("model.language_model.layers.") and not (include_head and is_head):
            continue
        out[key] = {"k": float(m.group("bpw")), "err": float(m.group("err"))}
    return out


def load_proxy_errors(
    path: str | Path, adapter=None, include_head: bool = False
) -> dict[str, dict]:
    p = Path(path)
    if p.suffix == ".json":
        d = json.loads(p.read_text(encoding="utf-8"))
        # allow {"errors": {...}} or flat mapping
        d = d.get("errors", d) if isinstance(d, dict) else d
        out = {}
        for k, v in d.items():
            nk = adapter.normalize_key(k) if adapter is not None else k
            is_head = (
                adapter.is_head_key(nk)
                if adapter is not None
                else (nk == "lm_head" or nk.startswith("lm_head."))
            )
            if is_head and not include_head:
                continue
            if isinstance(v, dict):
                out[nk] = {"k": float(v.get("k", v.get("bpw", 2.5))), "err": float(v["err"])}
            else:
                out[nk] = {"k": 2.5, "err": float(v)}
        return out
    return parse_proxy_log(p, adapter=adapter, include_head=include_head)


def load_sensitivity_file(path: str | Path, adapter=None) -> dict[str, float | dict[float, float]]:
    """Load optional sc_measure.py suffix-KLD sensitivities: {key: S_t} or {key: {k: kld}}."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"sensitivity file must contain a JSON object, got {type(raw).__name__}")
    data = raw.get("sensitivities", raw.get("sensitivity", raw))
    if not isinstance(data, dict):
        raise ValueError("sensitivity mapping must be a JSON object")
    out: dict[str, float | dict[float, float]] = {}
    for k, v in data.items():
        nk = adapter.normalize_key(k) if adapter is not None else str(k)
        if isinstance(v, dict):
            curve: dict[float, float] = {}
            for bk, kv in v.items():
                bf = _check_finite_pos(bk, f"sensitivity[{nk!r}] bitrate")
                kf = _check_finite_nonneg(kv, f"sensitivity[{nk!r}][{bk!r}]")
                curve[bf] = kf
            if not curve:
                raise ValueError(f"sensitivity curve for {nk!r} must be non-empty")
            out[nk] = curve
        else:
            out[nk] = _check_finite_nonneg(v, f"sensitivity[{nk!r}]")
    return out


def _eval_sensitivity_curve(curve: dict[float, float], bits: float) -> float:
    bf = float(bits)
    ks = sorted(curve)
    for k in ks:
        if abs(bf - k) <= 1e-9:
            return float(curve[k])
    if len(ks) == 1:
        return float(curve[ks[0]])
    if bf < ks[0]:
        k0, k1 = ks[0], ks[1]
    elif bf > ks[-1]:
        k0, k1 = ks[-2], ks[-1]
    else:
        k0, k1 = ks[0], ks[1]
        for i in range(len(ks) - 1):
            if ks[i] <= bf <= ks[i + 1]:
                k0, k1 = ks[i], ks[i + 1]
                break
    t = (bf - k0) / (k1 - k0)
    v0, v1 = float(curve[k0]), float(curve[k1])
    if v0 > 0.0 and v1 > 0.0:
        return float(math.exp((1.0 - t) * math.log(v0) + t * math.log(v1)))
    return float(max(0.0, (1.0 - t) * v0 + t * v1))


def kappa_at_layer(layer: int, knots: list[tuple[int, float]] | None = None) -> float:
    knots = knots or [[0, 2.0], [64, 2.0]]
    xs = [float(k) for k, _ in knots]
    ys = [float(v) for _, v in knots]
    return float(np.interp(float(layer), xs, ys))


def _depth_mult(u: float, prior: dict) -> float:
    dc = prior.get("depth_curve", {})
    xs = dc.get("knots_u") or [0.0, 1.0]
    ys = dc.get("mult") or [1.0, 1.0]
    return float(np.interp(float(u), [float(x) for x in xs], [float(y) for y in ys]))


def _tensor_error_at(bits: float, base_err: float, ref_bits: float, gamma: float) -> float:
    """Trellis MSE proxy decay: e(K) = e_ref * 2^(-gamma * (K - ref_bits))."""
    return float(base_err) * (2.0 ** (-float(gamma) * (float(bits) - float(ref_bits))))


def _check_finite_nonneg(val, name: str) -> float:
    try:
        v = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"prior field {name} must be numeric, got {val!r}") from exc
    if not math.isfinite(v) or v < 0.0:
        raise ValueError(f"prior field {name} must be finite and >= 0, got {val!r}")
    return v


def _check_finite_pos(val, name: str) -> float:
    try:
        v = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"prior field {name} must be numeric, got {val!r}") from exc
    if not math.isfinite(v) or v <= 0.0:
        raise ValueError(f"prior field {name} must be finite and > 0, got {val!r}")
    return v


def validate_prior(prior: dict) -> dict:
    """Validate prior schema, numeric invariants, allowed bitrates, and canonical role names."""
    from ..adapters.base import ROLES

    if not isinstance(prior, dict):
        raise ValueError(f"prior must be a JSON object (dict), got {type(prior).__name__}")
    valid_roles = set(ROLES)

    # Bitrate lists
    allowed_set = set(ALLOWED_BITRATES)
    for key in (
        "allowed_bits",
        "allowed_bits_mid",
        "allowed_bits_edge",
        "allowed_bits_head",
        "allowed_bits_trunk_upgrade",
    ):
        if key in prior and prior[key] is not None:
            vals = prior[key]
            if not isinstance(vals, list) or not vals:
                raise ValueError(f"prior.{key} must be a non-empty list")
            for b in vals:
                bf = _check_finite_pos(b, f"{key}[]")
                if bf not in allowed_set:
                    raise ValueError(f"prior.{key} contains unsupported EXL3 bitrate {b!r}")

    # Floors
    floors = prior.get("floors", {})
    if floors is not None and not isinstance(floors, dict):
        raise ValueError("prior.floors must be a dict")
    if isinstance(floors, dict):
        if "head_bits" in floors and floors["head_bits"] is not None:
            hb = _check_finite_pos(floors["head_bits"], "floors.head_bits")
            ab = prior.get("allowed_bits")
            if ab:
                max_ab = max(float(x) for x in ab)
                if hb > max_ab + 1e-9:
                    raise ValueError(
                        f"prior floors.head_bits ({hb}) exceeds max(allowed_bits) ({max_ab})"
                    )
        for fk in ("embed_bits", "mtp_bits", "vision_bits", "edge_min_bits"):
            if fk in floors and floors[fk] is not None:
                _check_finite_pos(floors[fk], f"floors.{fk}")
        el = floors.get("early_layer_min_bits")
        if el is not None:
            if not isinstance(el, dict):
                raise ValueError("prior.floors.early_layer_min_bits must be a dict")
            if "max_layer" not in el or "min_bits" not in el:
                raise ValueError(
                    "prior.floors.early_layer_min_bits requires 'max_layer' and 'min_bits'"
                )
            ml = el["max_layer"]
            if isinstance(ml, bool) or not isinstance(ml, int) or ml < 0:
                raise ValueError(
                    f"prior.floors.early_layer_min_bits.max_layer must be int >= 0, got {ml!r}"
                )
            _check_finite_pos(el["min_bits"], "floors.early_layer_min_bits.min_bits")
            el_roles = el.get("roles")
            if el_roles is not None:
                if not isinstance(el_roles, list) or not el_roles:
                    raise ValueError(
                        "prior.floors.early_layer_min_bits.roles must be a non-empty list"
                    )
                for rk in el_roles:
                    if rk not in valid_roles:
                        raise ValueError(
                            f"unknown role {rk!r} in prior.floors.early_layer_min_bits.roles"
                        )
        for rmap_key in ("role_min_bits", "role_max_bits"):
            rmap = floors.get(rmap_key)
            if rmap is not None:
                if not isinstance(rmap, dict):
                    raise ValueError(f"prior.floors.{rmap_key} must be a dict")
                for rk, rv in rmap.items():
                    if rk not in valid_roles:
                        raise ValueError(f"unknown role {rk!r} in prior.floors.{rmap_key}")
                    _check_finite_pos(rv, f"floors.{rmap_key}.{rk}")
        r_allowed = floors.get("role_allowed_bits")
        if r_allowed is not None:
            if not isinstance(r_allowed, dict):
                raise ValueError("prior.floors.role_allowed_bits must be a dict")
            for rk, rvs in r_allowed.items():
                if rk not in valid_roles:
                    raise ValueError(f"unknown role {rk!r} in prior.floors.role_allowed_bits")
                if not isinstance(rvs, list) or not rvs:
                    raise ValueError(
                        f"prior.floors.role_allowed_bits.{rk} must be a non-empty list"
                    )
                for b in rvs:
                    bf = _check_finite_pos(b, f"floors.role_allowed_bits.{rk}[]")
                    if bf not in allowed_set:
                        raise ValueError(
                            f"prior.floors.role_allowed_bits.{rk} contains unsupported bitrate {b!r}"
                        )

    # SuperTensor grouping flags
    upl = prior.get("uniform_per_layer_roles")
    if upl is not None:
        if not isinstance(upl, list):
            raise ValueError("prior.uniform_per_layer_roles must be a list")
        for rk in upl:
            if rk not in valid_roles:
                raise ValueError(f"unknown role {rk!r} in prior.uniform_per_layer_roles")
    if "tie_dense_mlp_gate_up" in prior and not isinstance(prior["tie_dense_mlp_gate_up"], bool):
        raise ValueError("prior.tie_dense_mlp_gate_up must be a boolean")
    if "sensitivity_alpha" in prior and prior["sensitivity_alpha"] is not None:
        _check_finite_nonneg(prior["sensitivity_alpha"], "sensitivity_alpha")

    # Role weights
    rw = prior.get("role_weights")
    if rw is not None:
        if not isinstance(rw, dict):
            raise ValueError("prior.role_weights must be a dict")
        for rk, rv in rw.items():
            if rk not in valid_roles:
                raise ValueError(f"unknown role {rk!r} in prior.role_weights")
            _check_finite_nonneg(rv, f"role_weights.{rk}")

    # Proxy error prior
    ppe = prior.get("proxy_error_prior")
    if ppe is not None:
        if not isinstance(ppe, dict):
            raise ValueError("prior.proxy_error_prior must be a dict")
        if "decay_gamma" in ppe:
            _check_finite_pos(ppe["decay_gamma"], "proxy_error_prior.decay_gamma")
        if "ref_bits" in ppe:
            _check_finite_pos(ppe["ref_bits"], "proxy_error_prior.ref_bits")
        tmr = ppe.get("trellis_mse_ratio")
        if tmr is not None:
            if not isinstance(tmr, dict) or not tmr:
                raise ValueError(
                    "prior.proxy_error_prior.trellis_mse_ratio must be a non-empty dict"
                )
            parsed_tmr: list[tuple[float, float]] = []
            for rk, rv in tmr.items():
                kf = _check_finite_pos(rk, "proxy_error_prior.trellis_mse_ratio key")
                vf = _check_finite_pos(rv, f"proxy_error_prior.trellis_mse_ratio[{rk!r}]")
                parsed_tmr.append((kf, vf))
            parsed_tmr.sort(key=lambda pair: pair[0])
            for (_k0, v0), (_k1, v1) in zip(parsed_tmr, parsed_tmr[1:], strict=False):
                if v1 > v0 + 1e-12:
                    raise ValueError(
                        "prior.proxy_error_prior.trellis_mse_ratio must be non-increasing with bitrate"
                    )
        bpr = ppe.get("base_per_role")
        if bpr is not None:
            if not isinstance(bpr, dict):
                raise ValueError("prior.proxy_error_prior.base_per_role must be a dict")
            for rk, rv in bpr.items():
                if rk not in valid_roles:
                    raise ValueError(
                        f"unknown role {rk!r} in prior.proxy_error_prior.base_per_role"
                    )
                _check_finite_nonneg(rv, f"proxy_error_prior.base_per_role.{rk}")

    # q exponent
    if "q" in prior and prior["q"] is not None:
        _check_finite_pos(prior["q"], "q")

    # Depth curve
    dc = prior.get("depth_curve")
    if dc is not None:
        if not isinstance(dc, dict):
            raise ValueError("prior.depth_curve must be a dict")
        mult = dc.get("mult")
        if mult is not None:
            if not isinstance(mult, list) or not mult:
                raise ValueError("prior.depth_curve.mult must be a non-empty list")
            for i, mv in enumerate(mult):
                _check_finite_nonneg(mv, f"depth_curve.mult[{i}]")

    # Byte model overheads
    bm = prior.get("byte_model")
    if bm is not None:
        if not isinstance(bm, dict):
            raise ValueError("prior.byte_model must be a dict")
        for ok in ("overhead_per_tensor_bytes", "head_overhead_bytes", "marker_bytes_per_tensor"):
            if ok in bm and bm[ok] is not None:
                _check_finite_nonneg(bm[ok], f"byte_model.{ok}")

    return prior


def _tensor_cost(err: float, eb: float, q: float) -> float:
    ef = float(err)
    if not math.isfinite(ef) or ef < 0.0:
        raise ValueError(f"proxy error must be finite and >= 0, got {err!r}")
    qf = float(q)
    if not math.isfinite(qf) or qf <= 0.0:
        raise ValueError(f"exponent q must be finite and > 0, got {q!r}")
    return float(eb * ((ef / max(eb, 1e-12)) ** qf))


def _pareto_prune(states: dict[int, tuple[float, dict[str, float]]]):
    """Keep only states whose cost strictly improves over every smaller-or-equal byte state."""
    out = []
    best = float("inf")
    for b in sorted(states):
        x, ch = states[b]
        if x < best - 1e-15:
            out.append((b, x, ch))
            best = x
    return out


def _options_signature(opts: list[TensorOption]):
    return tuple((float(o.bits), int(o.data_bytes), round(float(o.cost), 15)) for o in opts)


def _couple_moe_expert_gate_up(
    tensors: list[TensorSpec],
) -> list[tuple[tuple[TensorSpec, ...], list[TensorOption]]]:
    """Surgically lock ``gate_proj == up_proj`` bitrate on routed ``moe_expert`` pairs (exllamav3#502).

    Dense MLP layers (e.g. Qwen3.8-27B) are left uncoupled so dense trunk allocation is unchanged.
    """
    moe_gates: dict[str, TensorSpec] = {}
    moe_ups: dict[str, TensorSpec] = {}
    for t in tensors:
        if t.role != "moe_expert":
            continue
        if t.name.endswith(".gate_proj"):
            moe_gates[t.name[: -len(".gate_proj")]] = t
        elif t.name.endswith(".up_proj"):
            moe_ups[t.name[: -len(".up_proj")]] = t

    coupled_stems = set(moe_gates.keys()) & set(moe_ups.keys())
    if not coupled_stems:
        return [((t,), list(t.options)) for t in tensors]

    emitted_stems: set[str] = set()
    units: list[tuple[tuple[TensorSpec, ...], list[TensorOption]]] = []
    for t in tensors:
        if t.role == "moe_expert" and t.name.endswith((".gate_proj", ".up_proj")):
            stem = t.name.rsplit(".", 1)[0]
            if stem in coupled_stems:
                if stem in emitted_stems:
                    continue
                emitted_stems.add(stem)
                tg = moe_gates[stem]
                tu = moe_ups[stem]
                g_map = {float(o.bits): o for o in tg.options}
                u_map = {float(o.bits): o for o in tu.options}
                common = sorted(set(g_map.keys()) & set(u_map.keys()))
                if not common:
                    raise ValueError(
                        f"moe_expert gate/up pair {stem!r} has no shared bitrate options"
                    )
                combined_opts = [
                    TensorOption(
                        bits=float(k),
                        data_bytes=int(g_map[k].data_bytes) + int(u_map[k].data_bytes),
                        cost=float(g_map[k].cost) + float(u_map[k].cost),
                    )
                    for k in common
                ]
                units.append(((tg, tu), combined_opts))
                continue
        units.append(((t,), list(t.options)))
    return units


def _combine_group_unit(
    members: list[TensorSpec], label: str
) -> tuple[tuple[TensorSpec, ...], list[TensorOption]]:
    if len(members) == 1:
        return (members[0],), list(members[0].options)
    opt_maps = [{float(o.bits): o for o in t.options} for t in members]
    common = set(opt_maps[0].keys())
    for om in opt_maps[1:]:
        common &= set(om.keys())
    if not common:
        raise ValueError(f"super-tensor group {label!r} has no shared bitrate options")
    combined_opts = [
        TensorOption(
            bits=float(k),
            data_bytes=sum(int(om[k].data_bytes) for om in opt_maps),
            cost=sum(float(om[k].cost) for om in opt_maps),
        )
        for k in sorted(common)
    ]
    return tuple(members), combined_opts


def _group_tensors(layer: LayerSpec):
    """Group atomic SuperTensorGroups first, then couple MoE gate/up and merge identical signatures."""
    grouped_members: dict[str, list[TensorSpec]] = {}
    ungrouped: list[TensorSpec] = []
    for t in layer.tensors:
        if t.group_id is not None:
            grouped_members.setdefault(t.group_id, []).append(t)
        else:
            ungrouped.append(t)

    units: list[tuple[tuple[TensorSpec, ...], list[TensorOption]]] = []
    singleton_moe: list[TensorSpec] = []
    for gid, members in grouped_members.items():
        if len(members) == 1 and members[0].role == "moe_expert":
            singleton_moe.append(members[0])
        else:
            units.append(_combine_group_unit(members, gid))
    if singleton_moe or ungrouped:
        units.extend(_couple_moe_expert_gate_up(singleton_moe + ungrouped))

    groups = []
    seen: dict[tuple, int] = {}
    for unit_tensors, opts in units:
        sig = (len(unit_tensors), _options_signature(opts))
        if sig in seen:
            groups[seen[sig]][0].append(unit_tensors)
        else:
            seen[sig] = len(groups)
            groups.append(([unit_tensors], opts))
    return groups


def _lower_hull(pts):
    """Lower convex hull of (bytes, bits, cost) points sorted by bytes (min cost per bytes)."""
    ordered = sorted(pts, key=lambda p: (p[0], p[2]))
    dedup = []
    for p in ordered:
        if dedup and dedup[-1][0] == p[0]:
            if p[2] < dedup[-1][2]:
                dedup[-1] = p
        else:
            dedup.append(p)
    hull = []
    for p in dedup:
        while len(hull) >= 2:
            b1, _s1, c1 = hull[-2]
            b2, _s2, c2 = hull[-1]
            # pop if slope(p1,p2) >= slope(p1,p) (not convex lower hull)
            if (c2 - c1) * (p[0] - b1) >= (p[2] - c1) * (b2 - b1):
                hull.pop()
            else:
                break
        hull.append(p)
    return hull


def _group_frontier(tensors: list[TensorSpec], options):
    """Frontier for m identical tensors: (bytes_exact, cost, compact_choice)."""
    m = len(tensors)
    if m == 1:
        return [(int(o.data_bytes), float(o.cost), ((float(o.bits), 1),)) for o in options]
    hull = _lower_hull([(int(o.data_bytes), float(o.bits), float(o.cost)) for o in options])
    if len(hull) < 2:
        hull = sorted((int(o.data_bytes), float(o.bits), float(o.cost)) for o in options)
    best: dict[int, tuple[float, tuple]] = {}
    # Single-rate choices.
    for b, bits, c in hull:
        best[m * b] = (m * c, ((float(bits), m),))
    # Since costs are convex in bitrate, exact-sum optima use two adjacent hull vertices.
    for i in range(len(hull) - 1):
        b0, s0, c0 = hull[i]
        b1, s1, c1 = hull[i + 1]
        for k in range(1, m):
            nb = k * b0 + (m - k) * b1
            nc = k * c0 + (m - k) * c1
            prev = best.get(nb)
            if prev is None or nc < prev[0] - 1e-18:
                best[nb] = (nc, ((float(s0), k), (float(s1), m - k)))
    return [(b, v[0], v[1]) for b, v in sorted(best.items())]


def _expand_layer_choices(groups, compact) -> dict[str, float]:
    def _assign(item, bf: float, out: dict[str, float]) -> None:
        if isinstance(item, tuple):
            for t in item:
                out[t.name] = bf
        else:
            out[item.name] = bf

    if isinstance(compact, tuple) and compact and compact[0] == "__convex__":
        _tag, init_bits, segments, target_si = compact
        bits_vec = list(init_bits)
        for si in range(int(target_si) + 1):
            _slope, gi, _db, _dc, next_bits = segments[si]
            bits_vec[gi] = next_bits
        out: dict[str, float] = {}
        for (tensors, _opts), b in zip(groups, bits_vec, strict=False):
            bf = float(b)
            for item in tensors:
                _assign(item, bf, out)
        return out
    out: dict[str, float] = {}
    for (tensors, _opts), gch in zip(groups, compact, strict=False):
        idx = 0
        for bits, count in gch:
            for item in tensors[idx : idx + int(count)]:
                _assign(item, float(bits), out)
            idx += int(count)
        if idx != len(tensors):
            raise ValueError(
                f"internal DP choice expansion count mismatch: {idx} != {len(tensors)}"
            )
    return out


def _layer_frontier_fast(groups, bucket: int):
    """Minkowski-sum convex frontier for wide MoE layers (e.g. 768 distinct experts).

    Because per-tensor trellis MSE cost is convex in bitrate, sorting all per-tensor lower-hull
    upgrade segments by marginal cost-drop per byte traces the exact lower convex hull of the
    layer's additive (bytes, cost) frontier in O(M log M) time instead of O(G^3).
    """
    cur_bits: list[float] = []
    cur_b = 0
    cur_x = 0.0
    segments: list[tuple[float, int, int, float, float]] = []

    for gi, (tensors, opts) in enumerate(groups):
        m = len(tensors)
        hull = _lower_hull([(int(o.data_bytes), float(o.bits), float(o.cost)) for o in opts])
        if not hull:
            raise ValueError(f"group {gi} has no feasible bitrate options")
        b0, bits0, c0 = hull[0]
        cur_bits.append(float(bits0))
        cur_b += m * b0
        cur_x += m * c0
        for hi in range(len(hull) - 1):
            ba, _sa, ca = hull[hi]
            bb, sb, cb = hull[hi + 1]
            db = m * (bb - ba)
            dc = m * (cb - ca)
            if db <= 0:
                continue
            slope = dc / float(db)
            segments.append((slope, gi, db, dc, float(sb)))

    # Most negative slope (largest cost drop per byte) first.
    segments.sort(key=lambda s: s[0])

    # Record only the segment index si for the best (min-cost) point per bucket unit fb.
    seen: dict[int, tuple[float, int]] = {}
    fb0 = max(1, (cur_b + bucket - 1) // bucket)
    seen[fb0] = (cur_x, -1)

    for si, (_slope, _gi, db, dc, _next_bits) in enumerate(segments):
        cur_b += db
        cur_x += dc
        fb = max(1, (cur_b + bucket - 1) // bucket)
        prev = seen.get(fb)
        if prev is None or cur_x < prev[0] - 1e-18:
            seen[fb] = (cur_x, si)

    # Keep strictly decreasing cost across increasing fb; expand only the winning choice in DP.
    init_bits = tuple(cur_bits)
    fr: list[tuple[int, float, tuple]] = []
    best = float("inf")
    for fb in sorted(seen):
        xl, si = seen[fb]
        if xl < best - 1e-15:
            fr.append((fb, xl, ("__convex__", init_bits, segments, si)))
            best = xl
    return fr, groups


def _layer_frontier(layer: LayerSpec, bucket: int):
    groups = _group_tensors(layer)
    if len(groups) > 32:
        return _layer_frontier_fast(groups, bucket)
    sub_bucket = max(1, int(bucket) // 4)
    # states maps quantized byte key q -> (cost, exact_bytes, state_idx)
    # back_tables[gi] maps state_idx -> (prev_state_idx, gch)
    states: dict[int, tuple[float, int, int]] = {0: (0.0, 0, 0)}
    back_tables: list[list[tuple[int, tuple]]] = []
    min_b_so_far = 0
    for tensors, opts in groups:
        gf = _group_frontier(tensors, opts)
        g_min_b = min(b1 for b1, _x1, _gch in gf)
        min_b_so_far += g_min_b
        new_states: dict[int, tuple[float, int, int, tuple]] = {}
        for _q0, (x0, b0, idx0) in states.items():
            for b1, x1, gch in gf:
                b = b0 + b1
                # Reserve bucket 0 for exact minimum bytes so min_b never drifts upward.
                q = 0 if b <= min_b_so_far else 1 + (b - min_b_so_far - 1) // sub_bucket
                x = x0 + x1
                prev = new_states.get(q)
                if (
                    prev is None
                    or x < prev[0] - 1e-18
                    or (abs(x - prev[0]) <= 1e-18 and b < prev[1])
                ):
                    new_states[q] = (x, b, idx0, gch)
        # Pareto prune on quantized byte key q (cost is additive within a layer)
        states = {}
        back_table: list[tuple[int, tuple]] = []
        best = float("inf")
        for q in sorted(new_states):
            x, b, prev_idx, gch = new_states[q]
            if x < best - 1e-15:
                new_idx = len(back_table)
                back_table.append((prev_idx, gch))
                states[q] = (x, b, new_idx)
                best = x
        back_tables.append(back_table)

    def _reconstruct(final_idx: int) -> tuple:
        if not back_tables:
            return ()
        seq: list[tuple | None] = [None] * len(back_tables)
        idx = final_idx
        for gi in range(len(back_tables) - 1, -1, -1):
            prev_idx, gch = back_tables[gi][idx]
            seq[gi] = gch
            idx = prev_idx
        return tuple(seq)

    # round layer bytes up to bucket units; keep the min-cost option per rounded bucket
    fr: list[tuple[int, float, tuple]] = []
    seen: dict[int, tuple[float, int]] = {}
    for _q, (xl, bytes_exact, sidx) in states.items():
        fb = max(1, (bytes_exact + bucket - 1) // bucket)
        prev = seen.get(fb)
        if prev is None or xl < prev[0] - 1e-18:
            seen[fb] = (xl, sidx)
    # keep strictly decreasing cost across increasing fb; reconstruct choices once per survivor
    best = float("inf")
    for fb in sorted(seen):
        xl, sidx = seen[fb]
        if xl < best - 1e-15:
            fr.append((fb, xl, _reconstruct(sidx)))
            best = xl
    return fr, groups


def _layer_frontier_with_bytes(layer: LayerSpec, bucket: int):
    """Build layer frontier plus parallel exact_bytes list aligned with frontier entries."""
    fr, groups = _layer_frontier(layer, bucket)
    # Recompute exact_bytes per surviving frontier entry using compact representation.
    # For small exact layers (len(groups) <= 32), each group option has exact data_bytes.
    # For wide _layer_frontier_fast layers, compute via convex segments.
    opt_bytes_by_group = [
        {float(o.bits): int(o.data_bytes) for o in opts} for _tensors, opts in groups
    ]
    exact_bytes: list[int] = []
    for _fb, _xl, compact in fr:
        if isinstance(compact, tuple) and compact and compact[0] == "__convex__":
            _tag, init_bits, segments, target_si = compact
            bits_vec = list(init_bits)
            for si in range(int(target_si) + 1):
                _slope, gi, _db, _dc, next_bits = segments[si]
                bits_vec[gi] = next_bits
            eb_sum = 0
            for (tensors, _opts), b, ob_map in zip(
                groups, bits_vec, opt_bytes_by_group, strict=False
            ):
                eb_sum += len(tensors) * ob_map[float(b)]
            exact_bytes.append(eb_sum)
        else:
            eb_sum = 0
            for gch, ob_map in zip(compact, opt_bytes_by_group, strict=False):
                for bits, count in gch:
                    eb_sum += int(count) * ob_map[float(bits)]
            exact_bytes.append(eb_sum)
    return fr, groups, exact_bytes


def _option_bytes(t: TensorSpec, bits: float) -> int:
    for o in t.options:
        if abs(float(o.bits) - float(bits)) <= 1e-9:
            return int(o.data_bytes)
    return t.data_bytes(bits)


def _allocate_dp(
    layers: list[LayerSpec],
    data_budget_bytes: int,
    max_buckets: int = 4096,
) -> tuple[dict[str, float], int, float]:
    if not layers:
        raise ValueError("cannot allocate DP on empty layers list")
    if data_budget_bytes <= 0:
        raise ValueError("resident budget too small after overhead")
    bucket = max(1, int(math.ceil(data_budget_bytes / max_buckets)))
    nb = int(data_budget_bytes // bucket) + len(layers) + 6
    frontiers = []
    layer_groups = []
    frontier_exact_bytes = []
    for layer in layers:
        fr, groups, fr_eb = _layer_frontier_with_bytes(layer, bucket)
        if not fr:
            raise ValueError(f"layer {layer.index}: no feasible options")
        frontiers.append(fr)
        layer_groups.append(groups)
        frontier_exact_bytes.append(fr_eb)

    all_zero_kappa = all(abs(float(layer.kappa)) <= 1e-18 for layer in layers)
    dp = np.full(nb, np.inf, dtype=np.float64)
    dp[0] = 0.0
    back: list[np.ndarray] = []
    for layer, fr in zip(layers, frontiers, strict=False):
        kap = float(layer.kappa)
        new_dp = np.full(nb, np.inf, dtype=np.float64)
        new_back = np.full(nb, -1, dtype=np.int32)
        if all_zero_kappa:
            for fi, (fb, xl, _ch) in enumerate(fr):
                if fb >= nb:
                    continue
                cand = dp[: nb - fb] + xl
                tgt = new_dp[fb:]
                better = cand < tgt
                if better.any():
                    tgt[better] = cand[better]
                    new_back[fb:][better] = fi
        else:
            for fi, (fb, xl, _ch) in enumerate(fr):
                if fb >= nb:
                    continue
                prev = dp[: nb - fb]
                valid = np.isfinite(prev)
                cand = prev * (1.0 + kap * xl) + xl
                tgt = new_dp[fb:]
                better = valid & (cand < tgt)
                if better.any():
                    tgt[better] = cand[better]
                    new_back[fb:][better] = fi
        dp = new_dp
        back.append(new_back)

    order = np.argsort(dp)
    for cand in order:
        if not np.isfinite(dp[cand]):
            break
        b = int(cand)
        exact_sum = 0
        fi_path = [0] * len(layers)
        ok = True
        for li in range(len(layers) - 1, -1, -1):
            fi = int(back[li][b])
            if fi < 0:
                ok = False
                break
            fi_path[li] = fi
            exact_sum += frontier_exact_bytes[li][fi]
            b -= frontiers[li][fi][0]
        if not ok or b != 0 or exact_sum > data_budget_bytes:
            continue
        choices: dict[str, float] = {}
        for li, fi in enumerate(fi_path):
            compact = frontiers[li][fi][2]
            choices.update(_expand_layer_choices(layer_groups[li], compact))
        data_bytes = sum(
            _option_bytes(t, choices[t.name]) for layer in layers for t in layer.tensors
        )
        if data_bytes <= data_budget_bytes:
            kld, _per = _predicted_kld(layers, choices)
            return choices, data_bytes, kld
    raise ValueError("no feasible allocation within budget")


def _predicted_kld(
    layers: list[LayerSpec], choices: dict[str, float]
) -> tuple[float, dict[int, float]]:
    p = 0.0
    per_layer = {}
    for layer in layers:
        x = 0.0
        for t in layer.tensors:
            k = float(choices[t.name])
            cost = next((o.cost for o in t.options if abs(o.bits - k) < 1e-9), None)
            if cost is None:
                raise KeyError(f"{t.name}: K={k} not in options")
            x += cost
        per_layer[layer.index] = x
        kap = float(layer.kappa)
        p = (p + x) if abs(kap) <= 1e-18 else (p * (1.0 + kap * x) + x)
    return float(p), per_layer


def _parse_head_bits(head_bits: float | str | None) -> float | str | None:
    if head_bits is None:
        return None
    if isinstance(head_bits, str):
        s = head_bits.strip().lower()
        if s == "auto":
            return "auto"
        try:
            val = float(s)
        except ValueError as exc:
            raise ValueError(
                f"head_bits must be 'auto' or a float bitrate, got {head_bits!r}"
            ) from exc
        if not math.isfinite(val):
            raise ValueError(f"head_bits must be finite, got {head_bits!r}")
        return val
    val = float(head_bits)
    if not math.isfinite(val):
        raise ValueError(f"head_bits must be finite, got {head_bits!r}")
    return val


def _resolve_allowed(
    prior: dict,
    layer: int | None,
    is_edge: bool,
    is_head: bool,
    head_target: float | str | None = None,
    trunk_allowed: list[float] | None = None,
    role: str | None = None,
    allow_below_floor: bool = False,
) -> list[float]:
    floors = prior.get("floors", {})
    if is_head:
        head_floor = float(floors.get("head_bits", 6.0))
        if isinstance(head_target, str) and head_target == "auto":
            if allow_below_floor:
                cand = [4.0, 5.0, 6.0, 8.0]
            else:
                raw_head = (
                    floors.get("allowed_bits_head") or prior.get("allowed_bits_head") or [6.0, 8.0]
                )
                cand = [float(b) for b in raw_head if float(b) >= head_floor - 1e-9]
            allowed_h = sorted({b for b in cand if b in ALLOWED_BITRATES})
            if not allowed_h:
                raise ValueError("empty allowed bitrate set for lm_head auto DP")
            return allowed_h
        target = head_floor if head_target is None else float(head_target)
        if not allow_below_floor and target < head_floor - 1e-9:
            raise ValueError(f"head target {target} below floor {head_floor}")
        if target not in ALLOWED_BITRATES:
            raise ValueError(f"head target {target} not in allowed EXL3 bitrates")
        # Default pins lm_head at the floor (6.0 for Phase 4A); --head-bits can target higher
        # stock bitrates (8.0) cleanly while keeping the same global-DP accounting.
        return [target]
    all_bits = [float(b) for b in prior.get("allowed_bits", ALLOWED_BITRATES)]
    if trunk_allowed is not None:
        allowed = [float(b) for b in trunk_allowed]
    elif is_edge:
        allowed = [float(b) for b in prior.get("allowed_bits_edge", all_bits)]
    else:
        allowed = [float(b) for b in prior.get("allowed_bits_mid", all_bits)]
    if is_edge:
        edge_min = float(floors.get("edge_min_bits", 3.0))
        allowed = [b for b in allowed if b >= edge_min - 1e-9]
    early = floors.get("early_layer_min_bits")
    if isinstance(early, dict) and layer is not None:
        el_max = int(early["max_layer"])
        el_min = float(early["min_bits"])
        el_roles = set(early.get("roles") or ())
        if int(layer) <= el_max and (not el_roles or role in el_roles):
            allowed = [b for b in allowed if b >= el_min - 1e-9]
    role_min = floors.get("role_min_bits") or {}
    role_max = floors.get("role_max_bits") or {}
    role_allowed = floors.get("role_allowed_bits") or {}
    if role is not None:
        if role in role_min:
            allowed = [b for b in allowed if b >= float(role_min[role]) - 1e-9]
        if role in role_max:
            allowed = [b for b in allowed if b <= float(role_max[role]) + 1e-9]
        if role in role_allowed:
            ra = {float(x) for x in role_allowed[role]}
            allowed = [b for b in allowed if b in ra]
    if not allowed:
        raise ValueError(f"empty allowed bitrate set for layer={layer} edge={is_edge} role={role}")
    return sorted(set(allowed))


def _resolve_adapter_for_spec(spec, adapter):
    if adapter is not None:
        return adapter
    from ..adapters.base import FamilyAdapter, get_adapter

    try:
        return get_adapter(name=spec.family)
    except KeyError:
        return FamilyAdapter()


def build_layers(
    spec,
    prior: dict,
    proxy_errors: dict[str, dict] | None = None,
    adapter=None,
    allowed_bits_trunk: list[float] | None = None,
    head_bits: float | str | None = None,
    allow_below_floor: bool = False,
    sensitivity: dict[str, float | dict[float, float]] | None = None,
) -> list[LayerSpec]:
    """Build layered DP specs from adapter ModelSpec + prior (+ optional measured proxy errors)."""
    floors = prior.get("floors", {})
    head_floor = float(floors.get("head_bits", 6.0))
    parsed_head = _parse_head_bits(head_bits)
    head_target: float | str = head_floor if parsed_head is None else parsed_head
    edge_layers = int(prior.get("edge_layers", 5))
    ppe = prior.get("proxy_error_prior", {})
    ref_bits = float(ppe.get("ref_bits", 2.5))
    gamma = float(ppe.get("decay_gamma", 2.0))
    use_ratio_table = isinstance(ppe.get("trellis_mse_ratio"), dict) and bool(
        ppe.get("trellis_mse_ratio")
    )
    base_per_role = ppe.get("base_per_role", {})
    role_weights = prior.get("role_weights", {})
    q = float(prior.get("q", 1.00045))
    kappa_knots = prior.get("kappa_knots")
    eb = 4.0
    family_calibration = bool(prior.get("family_calibration", False))
    params_weight_power = float(prior.get("params_weight_power", 0.0))
    sens_alpha = float(prior.get("sensitivity_alpha", 1.0))
    analytic_overhead = str(prior.get("byte_model", {}).get("overhead_mode", "flat")) == (
        "analytic_suh_svh"
    )
    resolved_adapter = _resolve_adapter_for_spec(spec, adapter)
    super_groups = resolved_adapter.super_tensor_groups(spec, prior)
    member_to_gid: dict[str, str] = {}
    for g in super_groups:
        for m in g.members:
            member_to_gid[m] = g.group_id

    family_scale: dict[str, float] = {}
    if family_calibration and proxy_errors:
        fam_vals: dict[str, list[float]] = {}
        all_vals: list[float] = []
        for t in spec.trunk():
            if t.name not in proxy_errors:
                continue
            fam = resolved_adapter.tensor_family(t.name)
            err = float(proxy_errors[t.name]["err"])
            fam_vals.setdefault(fam, []).append(err)
            all_vals.append(err)
        if all_vals:
            all_vals.sort()
            global_med = all_vals[len(all_vals) // 2]
            for fam, vals in fam_vals.items():
                vals.sort()
                med = vals[len(vals) // 2]
                family_scale[fam] = float(global_med / med) if med > 1e-30 else 1.0

    # Pre-cache ratio table, allowed sets, and padded byte calculations for fast MoE builds.
    ratio_cache: dict[float, float] = {}

    def _cached_ratio(b: float) -> float:
        bf = float(b)
        v = ratio_cache.get(bf)
        if v is None:
            v = trellis_mse_ratio(bf, prior)
            ratio_cache[bf] = v
        return v

    ref_ratio = _cached_ratio(ref_bits) if use_ratio_table else 1.0
    allowed_cache: dict[tuple, list[float]] = {}
    early_cfg = floors.get("early_layer_min_bits")
    el_max = int(early_cfg["max_layer"]) if isinstance(early_cfg, dict) else -1
    bytes_cache: dict[tuple, int] = {}

    def _cached_bytes(t_shape: tuple[int, ...] | None, params: int, k: float) -> int:
        key = (t_shape, params, float(k))
        v = bytes_cache.get(key)
        if v is None:
            if t_shape is not None and len(t_shape) == 2:
                v = padded_exl3_data_bytes(t_shape, k)
            else:
                v = int(round(params * float(k) / 8.0))
            bytes_cache[key] = v
        return v

    def effective_base_err(t) -> float:
        u = t.depth_u if hasattr(t, "depth_u") else 0.0
        depth_m = _depth_mult(u, prior)
        role_scale = float(role_weights.get(t.role, 1.0))
        if params_weight_power:
            # Per-tensor output-error contribution scales with weight count: e_total ~ e_rel * params^p
            depth_m *= (float(t.params) / 1e6) ** params_weight_power
        if proxy_errors and t.name in proxy_errors:
            rec = proxy_errors[t.name]
            k_meas = float(rec.get("k", ref_bits))
            if use_ratio_table:
                base = float(rec["err"]) * (ref_ratio / _cached_ratio(k_meas))
            else:
                base = float(rec["err"]) * (2.0 ** (-gamma * (ref_bits - k_meas)))
            if family_calibration:
                fam = resolved_adapter.tensor_family(t.name)
                if fam in family_scale:
                    # family calibration normalises measured per-tensor-type proxy errors;
                    # role_weights act as a residual prior multiplier on top (1.0 = pure calibration)
                    return base * family_scale[fam] * role_scale * depth_m
        else:
            base = float(base_per_role.get(t.role, 0.01))
        return base * role_scale * depth_m

    def option_error(name: str, bits: float, base: float) -> float:
        if use_ratio_table:
            err = float(base) * (_cached_ratio(bits) / ref_ratio)
        else:
            err = _tensor_error_at(bits, base, ref_bits, gamma)
        if sensitivity is not None and name in sensitivity:
            s_val = sensitivity[name]
            if isinstance(s_val, dict):
                return _eval_sensitivity_curve(s_val, bits)
            return float(s_val) * (max(err, 0.0) ** sens_alpha)
        return err

    layers: list[LayerSpec] = []
    trunk = spec.trunk()
    by_layer: dict[int, list] = {}
    for t in trunk:
        by_layer.setdefault(int(t.layer if t.layer is not None else 0), []).append(t)

    for li in range(int(spec.n_layers)):
        tensors_info = by_layer.get(li, [])
        u = float(li) / max(int(spec.n_layers) - 1, 1)
        is_edge = li < edge_layers or li >= int(spec.n_layers) - edge_layers
        in_early = li <= el_max
        tspecs = []
        for t in tensors_info:
            ti = _TensorLike(name=t.name, params=t.params, role=t.role, layer=li, depth_u=u)
            base = effective_base_err(ti)
            ak = (is_edge, in_early, t.role)
            allowed_t = allowed_cache.get(ak)
            if allowed_t is None:
                allowed_t = _resolve_allowed(
                    prior,
                    li,
                    is_edge,
                    False,
                    trunk_allowed=allowed_bits_trunk,
                    role=t.role,
                )
                allowed_cache[ak] = allowed_t
            t_shape = tuple(int(x) for x in t.shape) if analytic_overhead else None
            opts = [
                TensorOption(
                    bits=float(k),
                    data_bytes=_cached_bytes(t_shape, int(t.params), float(k)),
                    cost=_tensor_cost(option_error(t.name, k, base), eb, q),
                )
                for k in allowed_t
            ]
            tspecs.append(
                TensorSpec(
                    name=t.name,
                    params=int(t.params),
                    role=t.role,
                    layer=li,
                    depth_u=u,
                    options=opts,
                    shape=t_shape,
                    group_id=member_to_gid.get(t.name),
                )
            )
        if tspecs:
            layers.append(
                LayerSpec(
                    index=li,
                    u=u,
                    kappa=kappa_at_layer(li, kappa_knots),
                    tensors=tspecs,
                )
            )

    # lm_head is a layer INSIDE the global DP with a strict >= head_bits floor
    head = spec.head()
    if head is not None:
        li = int(spec.n_layers)
        allowed = _resolve_allowed(
            prior,
            li,
            False,
            True,
            head_target=head_target,
            allow_below_floor=allow_below_floor,
        )
        if not allow_below_floor and allowed[0] < head_floor - 1e-9:
            raise ValueError(f"lm_head floor invariant violated: {allowed[0]} < {head_floor}")
        ti = _TensorLike(
            name=head.name, params=head.params, role="vocab_out", layer=None, depth_u=1.0
        )
        base = effective_base_err(ti)
        h_shape = tuple(int(x) for x in head.shape) if analytic_overhead else None
        opts = [
            TensorOption(
                bits=float(k),
                data_bytes=_cached_bytes(h_shape, int(head.params), float(k)),
                cost=_tensor_cost(option_error(head.name, k, base), eb, q),
            )
            for k in allowed
        ]
        layers.append(
            LayerSpec(
                index=li,
                u=1.0,
                kappa=kappa_at_layer(li, kappa_knots),
                tensors=[
                    TensorSpec(
                        name=head.name,
                        params=int(head.params),
                        role="vocab_out",
                        layer=None,
                        depth_u=1.0,
                        options=opts,
                        is_head=True,
                        shape=h_shape,
                    )
                ],
            )
        )
    return layers


def _build_grouped_dp_layers(
    spec,
    prior: dict,
    super_groups,
    proxy_errors: dict[str, dict] | None,
    resolved_adapter,
    allowed_bits_trunk: list[float] | None,
    head_target: float | str,
    allow_below_floor: bool,
    sensitivity: dict[str, float | dict[float, float]] | None,
) -> tuple[
    list[LayerSpec], dict[str, tuple[str, ...]], dict[str, tuple[int, tuple[int, ...] | None]]
]:
    """Vectorized SuperTensorGroup DP layer builder (keeps 30K+ MoE models under ~0.15 s)."""
    floors = prior.get("floors", {})
    head_floor = float(floors.get("head_bits", 6.0))
    edge_layers = int(prior.get("edge_layers", 5))
    ppe = prior.get("proxy_error_prior", {})
    ref_bits = float(ppe.get("ref_bits", 2.5))
    gamma = float(ppe.get("decay_gamma", 2.0))
    use_ratio_table = isinstance(ppe.get("trellis_mse_ratio"), dict) and bool(
        ppe.get("trellis_mse_ratio")
    )
    ratio_cache: dict[float, float] = {}

    def _cached_ratio(b: float) -> float:
        bf = float(b)
        v = ratio_cache.get(bf)
        if v is None:
            v = trellis_mse_ratio(bf, prior)
            ratio_cache[bf] = v
        return v

    ref_ratio = _cached_ratio(ref_bits) if use_ratio_table else 1.0
    base_per_role = ppe.get("base_per_role", {})
    role_weights = prior.get("role_weights", {})
    q = float(prior.get("q", 1.00045))
    kappa_knots = prior.get("kappa_knots")
    eb = 4.0
    inv_eb = 1.0 / max(eb, 1e-12)
    family_calibration = bool(prior.get("family_calibration", False))
    params_weight_power = float(prior.get("params_weight_power", 0.0))
    sens_alpha = float(prior.get("sensitivity_alpha", 1.0))
    analytic_overhead = str(prior.get("byte_model", {}).get("overhead_mode", "flat")) == (
        "analytic_suh_svh"
    )
    by_name = spec.by_key()

    family_scale: dict[str, float] = {}
    if family_calibration and proxy_errors:
        fam_vals: dict[str, list[float]] = {}
        all_vals: list[float] = []
        for t in spec.trunk():
            if t.name not in proxy_errors:
                continue
            fam = resolved_adapter.tensor_family(t.name)
            err = float(proxy_errors[t.name]["err"])
            fam_vals.setdefault(fam, []).append(err)
            all_vals.append(err)
        if all_vals:
            all_vals.sort()
            global_med = all_vals[len(all_vals) // 2]
            for fam, vals in fam_vals.items():
                vals.sort()
                med = vals[len(vals) // 2]
                family_scale[fam] = float(global_med / med) if med > 1e-30 else 1.0

    early_cfg = floors.get("early_layer_min_bits")
    el_max = int(early_cfg["max_layer"]) if isinstance(early_cfg, dict) else -1
    allowed_cache: dict[tuple, list[float]] = {}
    bytes_cache: dict[tuple, int] = {}

    def _cached_bytes(t_shape: tuple[int, ...] | None, params: int, k: float) -> int:
        key = (t_shape, params, float(k))
        v = bytes_cache.get(key)
        if v is None:
            v = (
                padded_exl3_data_bytes(t_shape, k)
                if (t_shape is not None and len(t_shape) == 2)
                else int(round(params * float(k) / 8.0))
            )
            bytes_cache[key] = v
        return v

    def _member_base(t, depth_m: float) -> float:
        role_scale = float(role_weights.get(t.role, 1.0))
        dm = (
            depth_m * ((float(t.params) / 1e6) ** params_weight_power)
            if params_weight_power
            else depth_m
        )
        if proxy_errors and t.name in proxy_errors:
            rec = proxy_errors[t.name]
            k_meas = float(rec.get("k", ref_bits))
            if use_ratio_table:
                base = float(rec["err"]) * (ref_ratio / _cached_ratio(k_meas))
            else:
                base = float(rec["err"]) * (2.0 ** (-gamma * (ref_bits - k_meas)))
            if family_calibration:
                fam = resolved_adapter.tensor_family(t.name)
                if fam in family_scale:
                    return base * family_scale[fam] * role_scale * dm
        else:
            base = float(base_per_role.get(t.role, 0.01))
        return base * role_scale * dm

    groups_by_layer: dict[int, list] = {}
    for g in super_groups:
        groups_by_layer.setdefault(int(g.layer if g.layer is not None else 0), []).append(g)

    group_members: dict[str, tuple[str, ...]] = {}
    member_geom: dict[str, tuple[int, tuple[int, ...] | None]] = {}
    layers: list[LayerSpec] = []
    for li in range(int(spec.n_layers)):
        l_groups = groups_by_layer.get(li, [])
        if not l_groups:
            continue
        u = float(li) / max(int(spec.n_layers) - 1, 1)
        depth_m = _depth_mult(u, prior)
        is_edge = li < edge_layers or li >= int(spec.n_layers) - edge_layers
        in_early = li <= el_max
        tspecs: list[TensorSpec] = []
        for g in l_groups:
            members_ti = [by_name[m] for m in g.members]
            group_members[g.group_id] = g.members
            for mti in members_ti:
                m_shape = tuple(int(x) for x in mti.shape) if analytic_overhead else None
                member_geom[mti.name] = (int(mti.params), m_shape)
            common: set[float] | None = None
            for mti in members_ti:
                ak = (is_edge, in_early, mti.role)
                al = allowed_cache.get(ak)
                if al is None:
                    al = _resolve_allowed(
                        prior,
                        li,
                        is_edge,
                        False,
                        trunk_allowed=allowed_bits_trunk,
                        role=mti.role,
                    )
                    allowed_cache[ak] = al
                al_set = set(al)
                common = al_set if common is None else (common & al_set)
            if not common:
                raise ValueError(f"super-tensor group {g.group_id!r} has no shared bitrate options")
            ks = sorted(common)
            k_factors = np.array(
                [
                    (_cached_ratio(k) / ref_ratio)
                    if use_ratio_table
                    else (2.0 ** (-gamma * (k - ref_bits)))
                    for k in ks
                ],
                dtype=np.float64,
            )
            bases = np.array([_member_base(mti, depth_m) for mti in members_ti], dtype=np.float64)
            errs = bases[:, None] * k_factors[None, :]
            if sensitivity is not None:
                for mi, mti in enumerate(members_ti):
                    if mti.name in sensitivity:
                        s_val = sensitivity[mti.name]
                        if isinstance(s_val, dict):
                            errs[mi, :] = [_eval_sensitivity_curve(s_val, k) for k in ks]
                        else:
                            errs[mi, :] = float(s_val) * np.power(
                                np.maximum(errs[mi, :], 0.0), sens_alpha
                            )
            if not np.all(np.isfinite(errs)) or np.any(errs < 0.0):
                raise ValueError(f"non-finite or negative proxy error in group {g.group_id!r}")
            total_costs = (eb * np.power(errs * inv_eb, q)).sum(axis=0)
            total_bytes = [
                sum(
                    _cached_bytes(member_geom[mti.name][1], member_geom[mti.name][0], k)
                    for mti in members_ti
                )
                for k in ks
            ]
            opts = [
                TensorOption(bits=float(k), data_bytes=int(db), cost=float(c))
                for k, db, c in zip(ks, total_bytes, total_costs, strict=False)
            ]
            single_shape = member_geom[members_ti[0].name][1] if len(members_ti) == 1 else None
            tspecs.append(
                TensorSpec(
                    name=g.group_id,
                    params=sum(int(mti.params) for mti in members_ti),
                    role=g.role,
                    layer=li,
                    depth_u=u,
                    options=opts,
                    shape=single_shape,
                    group_id=g.group_id,
                )
            )
        if tspecs:
            layers.append(
                LayerSpec(
                    index=li,
                    u=u,
                    kappa=kappa_at_layer(li, kappa_knots),
                    tensors=tspecs,
                )
            )

    head = spec.head()
    if head is not None:
        li = int(spec.n_layers)
        allowed = _resolve_allowed(
            prior,
            li,
            False,
            True,
            head_target=head_target,
            allow_below_floor=allow_below_floor,
        )
        if not allow_below_floor and allowed[0] < head_floor - 1e-9:
            raise ValueError(f"lm_head floor invariant violated: {allowed[0]} < {head_floor}")
        base = _member_base(head, _depth_mult(1.0, prior))
        h_shape = tuple(int(x) for x in head.shape) if analytic_overhead else None
        member_geom[head.name] = (int(head.params), h_shape)
        group_members[head.name] = (head.name,)
        opts = []
        for k in allowed:
            if use_ratio_table:
                err = base * (_cached_ratio(k) / ref_ratio)
            else:
                err = _tensor_error_at(k, base, ref_bits, gamma)
            if sensitivity is not None and head.name in sensitivity:
                s_val = sensitivity[head.name]
                if isinstance(s_val, dict):
                    err = _eval_sensitivity_curve(s_val, k)
                else:
                    err = float(s_val) * (max(err, 0.0) ** sens_alpha)
            opts.append(
                TensorOption(
                    bits=float(k),
                    data_bytes=_cached_bytes(h_shape, int(head.params), float(k)),
                    cost=_tensor_cost(err, eb, q),
                )
            )
        layers.append(
            LayerSpec(
                index=li,
                u=1.0,
                kappa=kappa_at_layer(li, kappa_knots),
                tensors=[
                    TensorSpec(
                        name=head.name,
                        params=int(head.params),
                        role="vocab_out",
                        layer=None,
                        depth_u=1.0,
                        options=opts,
                        is_head=True,
                        shape=h_shape,
                    )
                ],
            )
        )
    return layers, group_members, member_geom


@dataclass
class _TensorLike:
    name: str
    params: int
    role: str
    layer: int | None
    depth_u: float


def compute_fixed_overhead_and_guards(spec, prior: dict) -> tuple[int, int, int, bool]:
    """Compute exact (trunk_overhead, head_overhead, nonquant_guard_bytes, analytic_overhead)."""
    bm = prior.get("byte_model", {})
    per_tensor_overhead = int(bm.get("overhead_per_tensor_bytes", 165193))
    analytic_overhead = str(bm.get("overhead_mode", "flat")) == "analytic_suh_svh"
    marker_bytes = int(bm.get("marker_bytes_per_tensor", 4 if analytic_overhead else 0))

    def linear_overhead(t) -> int:
        if not analytic_overhead:
            return per_tensor_overhead
        shp = tuple(int(x) for x in t.shape)
        if len(shp) != 2:
            raise ValueError(f"analytic EXL3 overhead needs a 2-D linear shape, got {t.name} {shp}")
        # EXL3 stores .suh (in_features fp16) + .svh (out_features fp16) + marker.
        return (shp[0] + shp[1]) * 2 + marker_bytes

    head = spec.head()
    trunk_overhead = sum(linear_overhead(t) for t in spec.trunk())
    head_overhead = (
        linear_overhead(head)
        if (analytic_overhead and head is not None)
        else int(bm.get("head_overhead_bytes", 506884))
    )
    nonquant_guard_bytes = 0
    if bm.get("include_nonquant_guards", False):
        for t in spec.tensors:
            if t.is_embed or t.is_head or t.is_mtp or t.is_vision or t.is_sidecar:
                continue
            if t.is_quantizable_linear:
                continue
            nonquant_guard_bytes += t.guard_storage_bytes()
    return trunk_overhead, head_overhead, nonquant_guard_bytes, analytic_overhead


def predict_peak_vram_gib(
    resident_bytes: int,
    spec,
    kv_bits: int = 4,
    context_len: int = 8192,
    has_ple_disk: bool = False,
    os_platform: str = "linux",
) -> dict:
    """Parametric peak-VRAM predictor (Linux vs Windows WDDM) for ExLlamaV3 inference."""
    if os_platform not in ("linux", "windows_wddm"):
        raise ValueError(f"os_platform must be 'linux' or 'windows_wddm', got {os_platform!r}")
    if kv_bits not in (4, 8, 16):
        raise ValueError(f"kv_bits must be one of (4, 8, 16), got {kv_bits!r}")
    if int(context_len) <= 0:
        raise ValueError(f"context_len must be > 0, got {context_len!r}")
    if int(resident_bytes) < 0:
        raise ValueError(f"resident_bytes must be >= 0, got {resident_bytes!r}")

    gib = float(1024**3)
    resident_gib = float(resident_bytes) / gib

    kv_elem_bytes = {4: 0.525, 8: 1.03, 16: 2.0}[int(kv_bits)]
    kv_bytes = 0.0
    gdn_state_bytes = 0.0
    attn_layers_kv: dict[int, int] = {}
    gdn_layers_vd: dict[int, int] = {}
    has_moe = False
    for t in spec.trunk():
        li = int(t.layer if t.layer is not None else 0)
        if t.role == "attn_kv" and len(t.shape) == 2:
            attn_layers_kv[li] = attn_layers_kv.get(li, 0) + int(t.shape[0])
        elif t.role == "ssm_out" and len(t.shape) == 2:
            gdn_layers_vd[li] = int(t.shape[1])
        elif t.role == "moe_expert":
            has_moe = True

    for kv_dim_sum in attn_layers_kv.values():
        kv_bytes += float(kv_dim_sum) * float(context_len) * kv_elem_bytes

    tc = (
        spec.config.get("text_config")
        if isinstance(spec.config, dict) and isinstance(spec.config.get("text_config"), dict)
        else (spec.config if isinstance(spec.config, dict) else {})
    )
    key_hd = int(tc.get("linear_key_head_dim", 128) or 128)
    for vd in gdn_layers_vd.values():
        # FP32 recurrent matrix state per GDN layer: [num_v_heads, k_head_dim, v_head_dim] * 4 B.
        gdn_state_bytes += float(vd) * float(key_hd) * 4.0

    head = spec.head()
    vocab = int(head.shape[0]) if (head is not None and len(head.shape) == 2) else 0
    logits_gib = (float(vocab) * 2.0 * 256.0) / gib
    scratch_gib = 0.55 if has_moe else 0.45
    workspace_gib = scratch_gib + logits_gib
    ple_staging_gib = 0.125 if has_ple_disk else 0.0

    linux_overhead_gib = 0.55
    windows_wddm_overhead_gib = 1.65
    base_gib = resident_gib + (kv_bytes + gdn_state_bytes) / gib + workspace_gib + ple_staging_gib
    linux_gib = base_gib + linux_overhead_gib
    windows_wddm_gib = base_gib + windows_wddm_overhead_gib
    selected_overhead = linux_overhead_gib if os_platform == "linux" else windows_wddm_overhead_gib
    selected_peak = base_gib + selected_overhead

    return {
        "os_platform": os_platform,
        "kv_bits": int(kv_bits),
        "context_len": int(context_len),
        "has_ple_disk": bool(has_ple_disk),
        "resident_gib": round(resident_gib, 4),
        "kv_cache_gib": round(kv_bytes / gib, 4),
        "gdn_state_gib": round(gdn_state_bytes / gib, 4),
        "workspace_gib": round(workspace_gib, 4),
        "ple_staging_gib": round(ple_staging_gib, 4),
        "driver_overhead_gib": round(selected_overhead, 4),
        "selected_peak_gib": round(selected_peak, 4),
        "linux_gib": round(linux_gib, 4),
        "windows_wddm_gib": round(windows_wddm_gib, 4),
        "fits_12gb_linux": linux_gib <= 12.0,
        "fits_12gb_windows": windows_wddm_gib <= 12.0,
        "fits_16gb_linux": linux_gib <= 16.0,
        "fits_16gb_windows": windows_wddm_gib <= 16.0,
        "fits_24gb_linux": linux_gib <= 24.0,
        "fits_24gb_windows": windows_wddm_gib <= 24.0,
    }


def _check_alignment_warnings(spec) -> list[dict]:
    warnings: list[dict] = []
    for t in spec.trunk():
        if t.role != "moe_shared" or len(t.shape) != 2:
            continue
        d0, d1 = int(t.shape[0]), int(t.shape[1])
        if d0 % 128 != 0 or d1 % 128 != 0:
            warnings.append(
                {
                    "name": t.name,
                    "role": t.role,
                    "shape": [d0, d1],
                    "issue": "not_multiple_of_128",
                }
            )
    return warnings


def _audit_super_tensors(super_groups, choices: dict[str, float]) -> dict:
    groups_by_layer: dict[int | None, int] = {}
    moe_gu_by_layer: dict[int | None, set[float]] = {}
    moe_down_by_layer: dict[int | None, set[float]] = {}
    moe_expert_gates: dict[str, float] = {}
    moe_expert_ups: dict[str, float] = {}
    gate_up_mismatches = 0
    kv_mismatches = 0
    ple_kv_mismatches = 0
    for g in super_groups:
        groups_by_layer[g.layer] = groups_by_layer.get(g.layer, 0) + 1
        vals = [float(choices[m]) for m in g.members if m in choices]
        if g.role == "moe_expert":
            for m in g.members:
                if m not in choices:
                    continue
                if m.endswith(".gate_proj"):
                    moe_gu_by_layer.setdefault(g.layer, set()).add(float(choices[m]))
                    moe_expert_gates[m[: -len(".gate_proj")]] = float(choices[m])
                elif m.endswith(".up_proj"):
                    moe_gu_by_layer.setdefault(g.layer, set()).add(float(choices[m]))
                    moe_expert_ups[m[: -len(".up_proj")]] = float(choices[m])
                elif m.endswith(".down_proj"):
                    moe_down_by_layer.setdefault(g.layer, set()).add(float(choices[m]))
        if g.tie_reason in ("moe_uniform_gate_up", "moe_shared_gate_up", "dense_mlp_gate_up"):
            if len(set(vals)) > 1:
                gate_up_mismatches += 1
        elif g.tie_reason == "attn_kv_pair":
            if len(set(vals)) > 1:
                kv_mismatches += 1
        elif g.tie_reason == "ple_kv_pair":
            if len(set(vals)) > 1:
                ple_kv_mismatches += 1
    # Also audit same-expert gate_proj != up_proj independently of tie_reason (covers non-uniform priors).
    per_expert_gu_mismatches = sum(
        1
        for stem in set(moe_expert_gates) & set(moe_expert_ups)
        if abs(moe_expert_gates[stem] - moe_expert_ups[stem]) > 1e-9
    )
    if gate_up_mismatches == 0 and per_expert_gu_mismatches > 0:
        gate_up_mismatches = per_expert_gu_mismatches
    mixed_moe_layers = sum(
        1
        for li in set(moe_gu_by_layer) | set(moe_down_by_layer)
        if len(moe_gu_by_layer.get(li, set())) > 1 or len(moe_down_by_layer.get(li, set())) > 1
    )
    return {
        "n_groups": len(super_groups),
        "max_groups_per_layer": max(groups_by_layer.values(), default=0),
        "mixed_moe_layers": mixed_moe_layers,
        "gate_up_mismatches": gate_up_mismatches,
        "kv_mismatches": kv_mismatches,
        "ple_kv_mismatches": ple_kv_mismatches,
    }


def _find_prefill_int8_crossings(layers: list[LayerSpec], choices: dict[str, float]) -> list[dict]:
    crossings: list[dict] = []
    seen_groups: set[str] = set()
    for lyr in layers:
        for t in lyr.tensors:
            if t.is_head or t.name not in choices or not t.options:
                continue
            chosen = float(choices[t.name])
            min_opt = min(float(o.bits) for o in t.options)
            if (
                chosen > EXL3_INT8_PREFILL_MAX_K + 1e-9
                and min_opt <= EXL3_INT8_PREFILL_MAX_K + 1e-9
            ):
                dedup_key = t.group_id if t.group_id is not None else t.name
                if dedup_key in seen_groups:
                    continue
                seen_groups.add(dedup_key)
                crossings.append(
                    {
                        "name": dedup_key,
                        "role": t.role,
                        "layer": t.layer,
                        "chosen_bits": chosen,
                        "min_option_bits": min_opt,
                        "threshold_k": EXL3_INT8_PREFILL_MAX_K,
                    }
                )
    return crossings


def compile_allocation(
    spec,
    prior: dict,
    resident_budget_gb: float = 8.44,
    proxy_errors: dict[str, dict] | None = None,
    adapter=None,
    safety_margin_gb: float = 0.002,
    allowed_bits_trunk: list[float] | None = None,
    head_bits: float | str | None = None,
    allow_partial_proxy: bool = False,
    allow_below_floor: bool = False,
    sensitivity: dict[str, float | dict[float, float]] | None = None,
) -> dict:
    """Solve the global DP and return allocation dict + recipe YAML + floor checks."""
    validate_prior(prior)
    rb_gb = float(resident_budget_gb)
    sm_gb = float(safety_margin_gb)
    if not math.isfinite(rb_gb) or rb_gb <= 0.0:
        raise ValueError(f"resident_budget_gb must be finite and > 0, got {resident_budget_gb!r}")
    if not math.isfinite(sm_gb) or sm_gb < 0.0:
        raise ValueError(f"safety_margin_gb must be finite and >= 0, got {safety_margin_gb!r}")
    floors = prior.get("floors", {})
    head_floor = float(floors.get("head_bits", 6.0))
    parsed_head = _parse_head_bits(head_bits)
    is_head_auto = isinstance(parsed_head, str) and parsed_head == "auto"
    head_target: float | str = head_floor if parsed_head is None else parsed_head
    embed_bits = float(floors.get("embed_bits", 16.0))
    mtp_bits = float(floors.get("mtp_bits", 5.0))
    vision_bits = float(floors.get("vision_bits", 6.0))
    if not math.isfinite(head_floor) or head_floor < 6.0 - 1e-9:
        raise ValueError(f"prior lm_head floor {head_floor} violates hard >=6-bit invariant")
    allowed_head_set = _resolve_allowed(
        prior,
        None,
        False,
        True,
        head_target=head_target,
        allow_below_floor=allow_below_floor,
    )
    if not is_head_auto:
        ht = float(head_target)
        if not allow_below_floor and ht < head_floor - 1e-9:
            raise ValueError(f"lm_head target {ht} below prior floor {head_floor}")
        if ht not in ALLOWED_BITRATES:
            raise ValueError(f"lm_head target {ht} not in allowed EXL3 bitrates")
        allowed_head = floors.get("allowed_bits_head") or prior.get("allowed_bits_head")
        if not allow_below_floor and allowed_head and ht not in {float(x) for x in allowed_head}:
            raise ValueError(f"lm_head target {ht} not in allowed head targets {allowed_head}")
    if not math.isfinite(embed_bits) or abs(embed_bits - 16.0) > 1e-9:
        raise ValueError(f"prior embed bits {embed_bits} violates host BF16 (-eb 16) invariant")
    if not math.isfinite(mtp_bits) or mtp_bits < 5.0 - 1e-9:
        raise ValueError(f"prior MTP floor {mtp_bits} violates hard >=5-bit invariant")
    if not math.isfinite(vision_bits) or vision_bits <= 0.0:
        raise ValueError(f"prior vision_bits must be finite and > 0, got {vision_bits!r}")
    if proxy_errors is not None:
        if not proxy_errors:
            raise ValueError("proxy_errors is empty; pass proxy_errors=None to use prior only")
        trunk_names = {t.name for t in spec.trunk()}
        matched = len(trunk_names & set(proxy_errors.keys()))
        if matched == 0:
            raise ValueError(
                f"proxy_errors matched 0/{len(trunk_names)} trunk tensors "
                "(check key naming or adapter)"
            )
        if not allow_partial_proxy and matched < len(trunk_names):
            raise ValueError(
                f"proxy_errors matched only {matched}/{len(trunk_names)} trunk tensors; "
                "pass allow_partial_proxy=True (--allow-partial-proxy) to allow fallback"
            )
    head = spec.head()
    if sensitivity is not None:
        if not sensitivity:
            raise ValueError("sensitivity is empty; pass sensitivity=None to disable")
        valid_names = {t.name for t in spec.trunk()}
        if head is not None:
            valid_names.add(head.name)
        if not (valid_names & set(sensitivity.keys())):
            raise ValueError("sensitivity matched 0 tensors in model spec")
    trunk_overhead, head_overhead, nonquant_guard_bytes, analytic_overhead = (
        compute_fixed_overhead_and_guards(spec, prior)
    )
    # Automatically unlock allowed_bits_trunk_upgrade when resident_budget_gb exceeds the max
    # footprint achievable under allowed_bits_mid (so direct API callers match CLI behavior).
    eff_allowed_bits_trunk = allowed_bits_trunk
    if eff_allowed_bits_trunk is None and prior.get("allowed_bits_trunk_upgrade"):
        mid_bits = prior.get("allowed_bits_mid") or prior.get("allowed_bits", ALLOWED_BITRATES)
        max_mid = max(float(x) for x in mid_bits)
        trunk_params_check = sum(t.params for t in spec.trunk())
        hb_check = head_floor if is_head_auto else float(head_target)
        head_bytes_check = int(round(head.params * hb_check / 8.0)) if head is not None else 0
        max_default_gb = (
            trunk_params_check * max_mid / 8.0
            + head_bytes_check
            + trunk_overhead
            + head_overhead
            + nonquant_guard_bytes
        ) / 1e9
        if rb_gb > max_default_gb + 1e-6:
            eff_allowed_bits_trunk = prior.get("allowed_bits_trunk_upgrade") or prior.get(
                "allowed_bits", ALLOWED_BITRATES
            )
    resolved_adapter = _resolve_adapter_for_spec(spec, adapter)
    super_groups = resolved_adapter.super_tensor_groups(spec, prior)

    layers, group_members, _member_geom = _build_grouped_dp_layers(
        spec,
        prior,
        super_groups,
        proxy_errors,
        resolved_adapter,
        eff_allowed_bits_trunk,
        head_target,
        allow_below_floor,
        sensitivity,
    )
    all_zero_kappa = all(abs(float(lyr.kappa)) <= 1e-18 for lyr in layers)
    trunk_list = spec.trunk()
    n_trunk_tensors = len(trunk_list)
    fixed_overheads = trunk_overhead + head_overhead
    budget_bytes = int(round(float(resident_budget_gb) * 1e9))
    # keep a small safety margin below the hard cap (scaled down for tiny test budgets)
    margin_bytes = int(min(round(float(safety_margin_gb) * 1e9), max(0.0, 0.0005 * budget_bytes)))
    budget_bytes = int(budget_bytes - margin_bytes)
    data_budget = budget_bytes - fixed_overheads - nonquant_guard_bytes
    group_choices, data_bytes, kld = _allocate_dp(layers, data_budget)
    choices: dict[str, float] = {}
    for gid, k_val in group_choices.items():
        kf = float(k_val)
        for m in group_members[gid]:
            choices[m] = kf
    overhead_bytes = fixed_overheads
    predicted_resident_bytes = data_bytes + overhead_bytes + nonquant_guard_bytes

    # invariant checks
    head_target_ok = True
    if head is not None:
        if head.name not in choices:
            raise ValueError("lm_head not inside DP choices")
        hk = float(choices[head.name])
        if not allow_below_floor and hk < head_floor - 1e-9:
            raise ValueError(f"lm_head K={hk} violates >= {head_floor} floor")
        if is_head_auto:
            head_target_ok = hk in set(allowed_head_set)
            if not head_target_ok:
                raise ValueError(f"lm_head auto choice K={hk} not in {allowed_head_set}")
        else:
            ht = float(head_target)
            head_target_ok = abs(hk - ht) <= 1e-9
            if not head_target_ok:
                raise ValueError(f"lm_head K={hk} != target {ht}")
    allowed_check = set(ALLOWED_BITRATES) | {float(x) for x in prior.get("allowed_bits", ())}
    for k, v in choices.items():
        if float(v) not in allowed_check:
            raise ValueError(f"{k}: bitrate {v} not allowed")
    if predicted_resident_bytes > int(round(float(resident_budget_gb) * 1e9)):
        raise ValueError(
            f"predicted resident {predicted_resident_bytes / 1e9:.4f} GB > budget {resident_budget_gb} GB"
        )

    # accounting by group (uses exact 16x16 tile padding from precomputed option bytes)
    trunk_data = sum(
        _option_bytes(t, group_choices[t.name])
        for lyr in layers
        if lyr.index < int(spec.n_layers)
        for t in lyr.tensors
    )
    head_data = sum(
        _option_bytes(t, group_choices[t.name])
        for lyr in layers
        if lyr.index >= int(spec.n_layers)
        for t in lyr.tensors
    )
    super_summary = _audit_super_tensors(super_groups, choices)
    alignment_warnings = _check_alignment_warnings(spec)
    prefill_int8_crossings = _find_prefill_int8_crossings(layers, group_choices)
    peak_vram = predict_peak_vram_gib(
        predicted_resident_bytes,
        spec,
        kv_bits=4,
        context_len=8192,
        has_ple_disk=any(t.is_sidecar for t in spec.tensors),
        os_platform="linux",
    )
    embed = spec.embed()
    embed_bytes = int(round(embed.params * embed_bits / 8.0)) if embed is not None else 0
    mtp_bytes = sum(int(round(t.params * mtp_bits / 8.0)) for t in spec.mtp())
    vision_bytes = sum(int(round(t.params * vision_bits / 8.0)) for t in spec.vision())
    trunk_params = 0
    trunk_bits_num = 0.0
    hist: dict[str, int] = {}
    role_hist: dict[str, dict[str, int]] = {}
    n_buckets = 4
    bucket_bounds = [
        (
            int(round(b * spec.n_layers / n_buckets)),
            int(round((b + 1) * spec.n_layers / n_buckets)),
        )
        for b in range(n_buckets)
    ]
    bucket_p = [0] * n_buckets
    bucket_num = [0.0] * n_buckets
    bucket_hist: list[dict[str, int]] = [{} for _ in range(n_buckets)]
    n_quant_tensors = 0
    for t in trunk_list:
        trunk_params += t.params
        k = choices.get(t.name)
        if k is None:
            continue
        n_quant_tensors += 1
        trunk_bits_num += t.params * k
        ks = str(k)
        hist[ks] = hist.get(ks, 0) + 1
        rh = role_hist.setdefault(t.role, {})
        rh[ks] = rh.get(ks, 0) + 1
        if t.layer is not None:
            li = int(t.layer)
            for b, (lo, hi) in enumerate(bucket_bounds):
                if lo <= li < hi:
                    bucket_p[b] += t.params
                    bucket_num[b] += t.params * k
                    bh = bucket_hist[b]
                    bh[ks] = bh.get(ks, 0) + 1
                    break
    all_quant_params = trunk_params
    if head is not None:
        hk = choices[head.name]
        hks = str(hk)
        n_quant_tensors += 1
        all_quant_params += head.params
        hist[hks] = hist.get(hks, 0) + 1
        rh = role_hist.setdefault(head.role, {})
        rh[hks] = rh.get(hks, 0) + 1
    role_mean_bits = {}
    for role, h in role_hist.items():
        n = sum(h.values())
        role_mean_bits[role] = sum(float(k) * c for k, c in h.items()) / max(n, 1)
    depth_profile = {}
    for b, (lo, hi) in enumerate(bucket_bounds):
        if bucket_p[b] > 0:
            depth_profile[f"layers_{lo}_{hi - 1}"] = {
                "mean_bits": round(float(bucket_num[b] / bucket_p[b]), 4),
                "hist": {k: bucket_hist[b][k] for k in sorted(bucket_hist[b], key=float)},
            }
    clean_choices = dict(choices)
    avg_bits_trunk = trunk_bits_num / max(trunk_params, 1)
    # ExLlamaV3 recipes cover only "bits"-budgeted trunk tensors; head/MTP/vision take -hb/-mb/-vb.
    # lm_head is still chosen inside the global DP above (strict >= 6 floor); its selected bitrate
    # is surfaced as head_bits_for_convert and passed as -hb.
    recipe_choices = {k: v for k, v in clean_choices.items() if head is None or k != head.name}
    recipe = recipe_yaml(recipe_choices, target_bpw=None, include_head=False)
    alloc = {
        "family": spec.family,
        "model_name": spec.model_name,
        "resident_budget_gb": float(resident_budget_gb),
        "predicted_resident_gb": round(predicted_resident_bytes / 1e9, 4),
        "predicted_trunk_gb": round((trunk_data + trunk_overhead + nonquant_guard_bytes) / 1e9, 4),
        "predicted_head_gb": round((head_data + head_overhead) / 1e9, 4),
        "predicted_file_gb_excl_mtp": round(
            (trunk_data + head_data + embed_bytes + fixed_overheads + nonquant_guard_bytes) / 1e9, 4
        ),
        "predicted_file_gb_incl_mtp_vision": round(
            (
                trunk_data
                + head_data
                + embed_bytes
                + mtp_bytes
                + vision_bytes
                + fixed_overheads
                + nonquant_guard_bytes
            )
            / 1e9,
            4,
        ),
        "data_bytes": int(data_bytes),
        "overhead_bytes": int(overhead_bytes),
        "nonquant_guard_bytes": int(nonquant_guard_bytes),
        "overhead_mode": "analytic_suh_svh" if analytic_overhead else "flat",
        "n_trunk_tensors": int(n_trunk_tensors),
        "n_quant_tensors": n_quant_tensors,
        "trunk_params": int(trunk_params),
        "avg_bits_trunk": round(float(avg_bits_trunk), 4),
        "avg_bits_all_quant": round(float(data_bytes * 8 / max(all_quant_params, 1)), 4),
        "histogram": {k: hist[k] for k in sorted(hist, key=float)},
        "role_histogram": role_hist,
        "role_mean_bits": {k: round(v, 3) for k, v in sorted(role_mean_bits.items())},
        "depth_profile": depth_profile,
        "predicted_kld_proxy": kld,
        "objective_mode": "additive" if all_zero_kappa else "compounding",
        "exl3_int8_prefill_max_k": EXL3_INT8_PREFILL_MAX_K,
        "super_tensor_summary": super_summary,
        "alignment_warnings": alignment_warnings,
        "prefill_int8_crossings": prefill_int8_crossings,
        "predicted_peak_vram_gib": {
            "linux_gib": peak_vram["linux_gib"],
            "windows_wddm_gib": peak_vram["windows_wddm_gib"],
            "fits_12gb_linux": peak_vram["fits_12gb_linux"],
            "fits_12gb_windows": peak_vram["fits_12gb_windows"],
            "fits_16gb_linux": peak_vram["fits_16gb_linux"],
            "fits_16gb_windows": peak_vram["fits_16gb_windows"],
            "fits_24gb_linux": peak_vram["fits_24gb_linux"],
            "fits_24gb_windows": peak_vram["fits_24gb_windows"],
            "detail": peak_vram,
        },
        "head_bits_for_convert": float(choices[head.name]) if head is not None else None,
        "floors": {
            "head_bits": head_floor,
            "head_target_bits": head_target,
            "embed_bits": embed_bits,
            "mtp_bits": mtp_bits,
            "vision_bits": vision_bits,
            "edge_min_bits": float(floors.get("edge_min_bits", 3.0)),
        },
        "invariants": {
            "lm_head_in_global_dp": head is not None and head.name in choices,
            "lm_head_bits": float(choices[head.name]) if head is not None else None,
            "lm_head_floor_ok": (head is None) or float(choices[head.name]) >= head_floor - 1e-9,
            "lm_head_target_ok": head_target_ok,
            "lm_head_auto_dp": is_head_auto,
            "embed_host_bits": embed_bits,
            "mtp_floor_bits": mtp_bits,
            "allowed_bitrates": list(prior.get("allowed_bits", ALLOWED_BITRATES)),
            "analytic_overhead": analytic_overhead,
            "nonquant_guard_bytes": int(nonquant_guard_bytes),
            "byte_cap_ok": predicted_resident_bytes <= int(round(float(resident_budget_gb) * 1e9)),
        },
        "proxy_source": "measured" if proxy_errors else "prior",
        "sensitivity_source": "measured" if sensitivity is not None else "none",
        "prior_version": prior.get("version"),
        "choices": clean_choices,
    }
    return {"allocation": alloc, "recipe_yaml": recipe, "choices": clean_choices}


def _count_hist(ks) -> dict[str, int]:
    h: dict[str, int] = {}
    for k in ks:
        h[str(k)] = h.get(str(k), 0) + 1
    return {k: h[k] for k in sorted(h, key=float)}


def recipe_yaml(
    choices: dict[str, float], target_bpw: float | None = None, include_head: bool = True
) -> str:
    lines = []
    if target_bpw is not None:
        lines.append(f"achieved_bpw: {target_bpw:g}")
    lines.append("tensors:")
    for name in sorted(choices):
        if not include_head and (name == "lm_head" or name.startswith("lm_head.")):
            continue
        k = float(choices[name])
        ks = str(int(k)) if k.is_integer() else f"{k:g}"
        lines.append(f"  {name}: {ks}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------
# CLI helper
# ---------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compile a global DP EXL3 allocation recipe")
    ap.add_argument(
        "--model-dir", default=None, help="HF/EXL3 model directory (safetensors auto-shapes)"
    )
    ap.add_argument("--adapter", default=None, help="adapter name (default: auto-detect)")
    ap.add_argument("--prior", default=None, help="family prior JSON path")
    ap.add_argument("--resident-budget-gb", type=float, default=8.44)
    ap.add_argument(
        "--proxy-log", default=None, help="EXL3 conversion log or JSON with measured proxy errors"
    )
    ap.add_argument(
        "--sensitivity",
        default=None,
        help="optional sc_measure.py suffix-KLD sensitivity JSON ({key: S_t} or {key: {k: kld}})",
    )
    ap.add_argument(
        "--target-bpw",
        type=float,
        default=None,
        help="optional explicit trunk target bpw; values >2.5 unlock higher trunk bitrates",
    )
    ap.add_argument(
        "--head-bits",
        default=None,
        help="optional lm_head target ('auto' for DP choice, or float bitrate >= prior floor)",
    )
    ap.add_argument("--out-recipe", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument(
        "--geometry-27b",
        action="store_true",
        help="offline solve for Qwen3.8-27B verified geometry (no model dir needed)",
    )
    ap.add_argument(
        "--allow-geometry-fallback",
        action="store_true",
        default=False,
        help="allow config-only geometry fallback when model-dir has no safetensors",
    )
    ap.add_argument(
        "--allow-partial-proxy",
        action="store_true",
        default=False,
        help="allow --proxy-log matching <100%% of trunk tensors (fallback to prior for rest)",
    )
    ap.add_argument(
        "--allow-below-floor",
        action="store_true",
        default=False,
        help="explicitly opt in to head_bits below the prior's 6-bit floor (e.g. ablations)",
    )
    args = ap.parse_args(argv)

    from ..adapters import get_adapter, load_prior
    from ..adapters.qwen3_hybrid import build_qwen38_27b_spec
    from .atomic_io import atomic_write_text

    if args.geometry_27b and args.model_dir:
        raise ValueError("--geometry-27b and --model-dir are mutually exclusive")
    if args.geometry_27b:
        if args.adapter is not None and args.adapter != "qwen3_hybrid":
            raise ValueError(
                f"--geometry-27b only supports adapter 'qwen3_hybrid', got {args.adapter!r}"
            )
        adapter = get_adapter(name="qwen3_hybrid")
        spec = build_qwen38_27b_spec()
    else:
        if not args.model_dir:
            ap.error("--model-dir or --geometry-27b required")
        adapter = get_adapter(args.model_dir, args.adapter)
        spec = adapter.load_model_spec(
            args.model_dir, allow_geometry_fallback=bool(args.allow_geometry_fallback)
        )
    prior_path = (
        Path(args.prior)
        if args.prior
        else (Path(__file__).resolve().parents[1] / "priors" / adapter.prior_filename)
    )
    prior = load_prior(prior_path)
    parsed_head_bits = _parse_head_bits(args.head_bits)
    is_head_auto = isinstance(parsed_head_bits, str) and parsed_head_bits == "auto"
    proxy = (
        load_proxy_errors(args.proxy_log, adapter=adapter, include_head=is_head_auto)
        if args.proxy_log
        else None
    )
    sensitivity = (
        load_sensitivity_file(args.sensitivity, adapter=adapter) if args.sensitivity else None
    )
    budget_gb = args.resident_budget_gb
    trunk_allowed = None
    trunk = spec.trunk()
    head = spec.head()
    trunk_overhead, head_overhead, nonquant, _analytic = compute_fixed_overhead_and_guards(
        spec, prior
    )
    overhead = trunk_overhead + head_overhead
    trunk_params = sum(t.params for t in trunk)
    head_floor = float(prior.get("floors", {}).get("head_bits", 6.0))
    hb = head_floor if (parsed_head_bits is None or is_head_auto) else float(parsed_head_bits)
    head_bytes = int(round(head.params * hb / 8.0)) if head is not None else 0
    mid_bits = prior.get("allowed_bits_mid") or prior.get("allowed_bits", ALLOWED_BITRATES)
    max_mid = max(float(x) for x in mid_bits)
    if args.target_bpw is not None:
        # Convert trunk target bpw to a resident budget using the prior byte model.
        # Targets above the prior's default trunk set (>2.5 bpw for v6) unlock the wider
        # allowed_bits set so the allocator can actually reach the requested bitrate.
        budget_gb = (trunk_params * args.target_bpw / 8.0 + head_bytes + overhead + nonquant) / 1e9
        if args.target_bpw > max_mid + 1e-9:
            trunk_allowed = prior.get("allowed_bits_trunk_upgrade") or prior.get(
                "allowed_bits", ALLOWED_BITRATES
            )
    else:
        # Unlock higher trunk bitrates when --resident-budget-gb exceeds the max footprint
        # achievable under allowed_bits_mid (leaves <=8.44 GB 27B default trunk bit-set unchanged).
        max_default_gb = (trunk_params * max_mid / 8.0 + head_bytes + overhead + nonquant) / 1e9
        if budget_gb > max_default_gb + 1e-6:
            trunk_allowed = prior.get("allowed_bits_trunk_upgrade") or prior.get(
                "allowed_bits", ALLOWED_BITRATES
            )
    res = compile_allocation(
        spec,
        prior,
        resident_budget_gb=budget_gb,
        proxy_errors=proxy,
        adapter=adapter,
        allowed_bits_trunk=trunk_allowed,
        head_bits=parsed_head_bits,
        allow_partial_proxy=bool(args.allow_partial_proxy),
        allow_below_floor=bool(args.allow_below_floor),
        sensitivity=sensitivity,
    )
    atomic_write_text(args.out_recipe, res["recipe_yaml"])
    atomic_write_text(args.out_json, json.dumps(res["allocation"], indent=1))
    alloc = res["allocation"]
    print(
        json.dumps(
            {
                k: alloc[k]
                for k in (
                    "predicted_resident_gb",
                    "resident_budget_gb",
                    "avg_bits_trunk",
                    "histogram",
                    "role_mean_bits",
                    "invariants",
                    "proxy_source",
                )
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
