"""Global VRAM-aware DP bit allocator for stock EXL3 on hybrid models.

Inputs
------
* Model geometry from an adapter (safetensors auto-shapes preferred; config fallback).
* Portable family prior JSON (role weights, normalized depth curve, decay gamma, floors).
* Optional measured EXL3 proxy errors (``Quantized: <key> bpw: K proxy_err: e`` log lines).

Hard invariants enforced here
-----------------------------
* ``lm_head`` is a layer inside the global DP with a strict ``>= head_bits`` floor (default 6).
* Allowed EXL3 mul1 bitrates: {2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0}.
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

ALLOWED_BITRATES = (2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0)
PROXY_LINE_RE = re.compile(
    r"Quantized:\s+(?P<key>\S+)\s+bpw:\s+(?P<bpw>[0-9.]+)\s+proxy_err:\s+(?P<err>[0-9.eE+-]+)"
)


@dataclass
class TensorOption:
    bits: float
    data_bytes: int
    cost: float


@dataclass
class TensorSpec:
    name: str
    params: int
    role: str
    layer: int | None
    depth_u: float
    options: list[TensorOption]
    is_head: bool = False
    fixed_bits: float | None = None

    def data_bytes(self, bits: float) -> int:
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


def parse_proxy_log(path: str | Path, adapter=None) -> dict[str, dict]:
    """Parse EXL3 conversion log proxy errors: {normalized_key: {k, err}}."""
    out: dict[str, dict] = {}
    for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        m = PROXY_LINE_RE.search(line)
        if not m:
            continue
        key = m.group("key")
        if adapter is not None:
            key = adapter.normalize_key(key)
        if not key.startswith("model.language_model.layers."):
            continue
        out[key] = {"k": float(m.group("bpw")), "err": float(m.group("err"))}
    return out


def load_proxy_errors(path: str | Path, adapter=None) -> dict[str, dict]:
    p = Path(path)
    if p.suffix == ".json":
        d = json.loads(p.read_text(encoding="utf-8"))
        # allow {"errors": {...}} or flat mapping
        d = d.get("errors", d) if isinstance(d, dict) else d
        out = {}
        for k, v in d.items():
            nk = adapter.normalize_key(k) if adapter is not None else k
            if isinstance(v, dict):
                out[nk] = {"k": float(v.get("k", v.get("bpw", 2.5))), "err": float(v["err"])}
            else:
                out[nk] = {"k": 2.5, "err": float(v)}
        return out
    return parse_proxy_log(p, adapter=adapter)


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

    Dense MLP layers (e.g. Qwen3.8-27B) are untouched so v1.0.x 27B recipes stay bit-identical.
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


def _group_tensors(layer: LayerSpec):
    """Group tensor units with identical option profiles (e.g. 256 identical routed experts)."""
    units = _couple_moe_expert_gate_up(layer.tensors)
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
    for layer in layers:
        fr, groups = _layer_frontier(layer, bucket)
        if not fr:
            raise ValueError(f"layer {layer.index}: no feasible options")
        frontiers.append(fr)
        layer_groups.append(groups)

    dp = np.full(nb, np.inf, dtype=np.float64)
    dp[0] = 0.0
    back: list[np.ndarray] = []
    for layer, fr in zip(layers, frontiers, strict=False):
        kap = float(layer.kappa)
        new_dp = np.full(nb, np.inf, dtype=np.float64)
        new_back = np.full(nb, -1, dtype=np.int32)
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
        choices: dict[str, float] = {}
        b = int(cand)
        ok = True
        for li in range(len(layers) - 1, -1, -1):
            fi = int(back[li][b])
            if fi < 0:
                ok = False
                break
            fb, _xl, compact = frontiers[li][fi]
            choices.update(_expand_layer_choices(layer_groups[li], compact))
            b -= fb
        if not ok or b != 0:
            continue
        data_bytes = sum(
            int(round(t.params * choices[t.name] / 8.0)) for layer in layers for t in layer.tensors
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
        p = p * (1.0 + float(layer.kappa) * x) + x
    return float(p), per_layer


def _resolve_allowed(
    prior: dict,
    layer: int | None,
    is_edge: bool,
    is_head: bool,
    head_target: float | None = None,
    trunk_allowed: list[float] | None = None,
    role: str | None = None,
    allow_below_floor: bool = False,
) -> list[float]:
    if is_head:
        head_floor = float(prior.get("floors", {}).get("head_bits", 6.0))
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
        edge_min = float(prior.get("floors", {}).get("edge_min_bits", 3.0))
        allowed = [b for b in allowed if b >= edge_min - 1e-9]
    floors = prior.get("floors", {})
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


def build_layers(
    spec,
    prior: dict,
    proxy_errors: dict[str, dict] | None = None,
    adapter=None,
    allowed_bits_trunk: list[float] | None = None,
    head_bits: float | None = None,
    allow_below_floor: bool = False,
) -> list[LayerSpec]:
    """Build layered DP specs from adapter ModelSpec + prior (+ optional measured proxy errors)."""
    floors = prior.get("floors", {})
    head_floor = float(floors.get("head_bits", 6.0))
    head_target = head_floor if head_bits is None else float(head_bits)
    edge_layers = int(prior.get("edge_layers", 5))
    ppe = prior.get("proxy_error_prior", {})
    ref_bits = float(ppe.get("ref_bits", 2.5))
    gamma = float(ppe.get("decay_gamma", 2.0))
    base_per_role = ppe.get("base_per_role", {})
    role_weights = prior.get("role_weights", {})
    q = float(prior.get("q", 1.00045))
    kappa_knots = prior.get("kappa_knots")
    eb = 4.0
    family_calibration = bool(prior.get("family_calibration", False))
    params_weight_power = float(prior.get("params_weight_power", 0.0))

    # Family calibration (Phase 3 P1b-validated): normalise each tensor-type's median measured
    # proxy error to the global median so allocation does not starve families whose proxy errors
    # are systematically small, then anchor the trellis MSE decay at each tensor's measured bitrate.
    family_scale: dict[str, float] = {}
    if family_calibration and proxy_errors:
        fam_vals: dict[str, list[float]] = {}
        all_vals: list[float] = []
        for t in spec.trunk():
            if t.name not in proxy_errors:
                continue
            fam = adapter.tensor_family(t.name) if adapter is not None else t.role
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

    def effective_base_err(t) -> float:
        u = t.depth_u if hasattr(t, "depth_u") else 0.0
        depth_m = _depth_mult(u, prior)
        role_scale = float(role_weights.get(t.role, 1.0))
        if params_weight_power:
            # Per-tensor output-error contribution scales with weight count: e_total ~ e_rel * params^p
            depth_m *= (float(t.params) / 1e6) ** params_weight_power
        if proxy_errors and t.name in proxy_errors:
            rec = proxy_errors[t.name]
            base = float(rec["err"]) * (
                2.0 ** (-gamma * (ref_bits - float(rec.get("k", ref_bits))))
            )
            if family_calibration:
                fam = adapter.tensor_family(t.name) if adapter is not None else t.role
                if fam in family_scale:
                    # family calibration normalises measured per-tensor-type proxy errors;
                    # role_weights act as a residual prior multiplier on top (1.0 = pure calibration)
                    return base * family_scale[fam] * role_scale * depth_m
        else:
            base = float(base_per_role.get(t.role, 0.01))
        return base * role_scale * depth_m

    layers: list[LayerSpec] = []
    trunk = spec.trunk()
    by_layer: dict[int, list] = {}
    for t in trunk:
        by_layer.setdefault(int(t.layer if t.layer is not None else 0), []).append(t)

    for li in range(int(spec.n_layers)):
        tensors_info = by_layer.get(li, [])
        u = float(li) / max(int(spec.n_layers) - 1, 1)
        is_edge = li < edge_layers or li >= int(spec.n_layers) - edge_layers
        tspecs = []
        for t in tensors_info:
            ti = _TensorLike(name=t.name, params=t.params, role=t.role, layer=li, depth_u=u)
            base = effective_base_err(ti)
            allowed_t = _resolve_allowed(
                prior,
                li,
                is_edge,
                False,
                trunk_allowed=allowed_bits_trunk,
                role=t.role,
            )
            opts = []
            for k in allowed_t:
                err = _tensor_error_at(k, base, ref_bits, gamma)
                opts.append(
                    TensorOption(
                        bits=float(k),
                        data_bytes=int(round(t.params * float(k) / 8.0)),
                        cost=_tensor_cost(err, eb, q),
                    )
                )
            tspecs.append(
                TensorSpec(
                    name=t.name,
                    params=int(t.params),
                    role=t.role,
                    layer=li,
                    depth_u=u,
                    options=opts,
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
        opts = []
        for k in allowed:
            err = _tensor_error_at(k, base, ref_bits, gamma)
            opts.append(
                TensorOption(
                    bits=float(k),
                    data_bytes=int(round(head.params * float(k) / 8.0)),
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
                    )
                ],
            )
        )
    return layers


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


def compile_allocation(
    spec,
    prior: dict,
    resident_budget_gb: float = 8.44,
    proxy_errors: dict[str, dict] | None = None,
    adapter=None,
    safety_margin_gb: float = 0.002,
    allowed_bits_trunk: list[float] | None = None,
    head_bits: float | None = None,
    allow_partial_proxy: bool = False,
    allow_below_floor: bool = False,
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
    head_target = head_floor if head_bits is None else float(head_bits)
    embed_bits = float(floors.get("embed_bits", 16.0))
    mtp_bits = float(floors.get("mtp_bits", 5.0))
    vision_bits = float(floors.get("vision_bits", 6.0))
    if not math.isfinite(head_floor) or head_floor < 6.0 - 1e-9:
        raise ValueError(f"prior lm_head floor {head_floor} violates hard >=6-bit invariant")
    if not math.isfinite(head_target) or (
        not allow_below_floor and head_target < head_floor - 1e-9
    ):
        raise ValueError(f"lm_head target {head_target} below prior floor {head_floor}")
    if head_target not in ALLOWED_BITRATES:
        raise ValueError(f"lm_head target {head_target} not in allowed EXL3 bitrates")
    allowed_head = floors.get("allowed_bits_head") or prior.get("allowed_bits_head")
    if (
        not allow_below_floor
        and allowed_head
        and float(head_target) not in {float(x) for x in allowed_head}
    ):
        raise ValueError(f"lm_head target {head_target} not in allowed head targets {allowed_head}")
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
    trunk_overhead, head_overhead, nonquant_guard_bytes, analytic_overhead = (
        compute_fixed_overhead_and_guards(spec, prior)
    )

    layers = build_layers(
        spec,
        prior,
        proxy_errors,
        adapter=adapter,
        allowed_bits_trunk=allowed_bits_trunk,
        head_bits=head_target,
        allow_below_floor=allow_below_floor,
    )
    n_trunk_tensors = sum(len(lyr.tensors) for lyr in layers if lyr.index < int(spec.n_layers))
    fixed_overheads = trunk_overhead + head_overhead
    budget_bytes = int(round(float(resident_budget_gb) * 1e9))
    # keep a small safety margin below the hard cap (scaled down for tiny test budgets)
    margin_bytes = int(min(round(float(safety_margin_gb) * 1e9), max(0.0, 0.0005 * budget_bytes)))
    budget_bytes = int(budget_bytes - margin_bytes)
    data_budget = budget_bytes - fixed_overheads - nonquant_guard_bytes
    choices, data_bytes, kld = _allocate_dp(layers, data_budget)
    overhead_bytes = fixed_overheads
    predicted_resident_bytes = data_bytes + overhead_bytes + nonquant_guard_bytes

    # invariant checks
    if head is not None:
        if head.name not in choices:
            raise ValueError("lm_head not inside DP choices")
        hk = float(choices[head.name])
        if not allow_below_floor and hk < head_floor - 1e-9:
            raise ValueError(f"lm_head K={hk} violates >= {head_floor} floor")
        if abs(hk - head_target) > 1e-9:
            raise ValueError(f"lm_head K={hk} != target {head_target}")
    for k, v in choices.items():
        if float(v) not in ALLOWED_BITRATES and float(v) not in prior.get(
            "allowed_bits", ALLOWED_BITRATES
        ):
            raise ValueError(f"{k}: bitrate {v} not allowed")
    if predicted_resident_bytes > int(round(float(resident_budget_gb) * 1e9)):
        raise ValueError(
            f"predicted resident {predicted_resident_bytes / 1e9:.4f} GB > budget {resident_budget_gb} GB"
        )

    # accounting by group
    trunk_choices = {k: v for k, v in choices.items() if head is None or k != head.name}
    trunk_data = sum(
        int(round(t.params * trunk_choices[t.name] / 8.0))
        for lyr in layers
        if lyr.index < int(spec.n_layers)
        for t in lyr.tensors
    )
    head_data = int(round(head.params * choices[head.name] / 8.0)) if head is not None else 0
    embed = spec.embed()
    embed_bytes = int(round(embed.params * embed_bits / 8.0)) if embed is not None else 0
    mtp_bytes = sum(int(round(t.params * mtp_bits / 8.0)) for t in spec.mtp())
    vision_bytes = sum(int(round(t.params * vision_bits / 8.0)) for t in spec.vision())
    trunk_params = sum(t.params for t in spec.trunk())
    quant_tensors = [(t, choices[t.name]) for t in spec.trunk() if t.name in choices]
    if head is not None:
        quant_tensors.append((head, choices[head.name]))
    hist: dict[str, int] = {}
    role_hist: dict[str, dict[str, int]] = {}
    for t, k in quant_tensors:
        hist[str(k)] = hist.get(str(k), 0) + 1
        role_hist.setdefault(t.role, {})
        role_hist[t.role][str(k)] = role_hist[t.role].get(str(k), 0) + 1
    role_mean_bits = {}
    for role, h in role_hist.items():
        n = sum(h.values())
        role_mean_bits[role] = sum(float(k) * c for k, c in h.items()) / max(n, 1)
    depth_profile = {}
    n_buckets = 4
    for b in range(n_buckets):
        lo = int(round(b * spec.n_layers / n_buckets))
        hi = int(round((b + 1) * spec.n_layers / n_buckets))
        items = [
            (t, choices[t.name])
            for t in spec.trunk()
            if t.layer is not None and lo <= t.layer < hi and t.name in choices
        ]
        if items:
            p_sum = sum(t.params for t, _ in items)
            mean_bits = sum(t.params * k for t, k in items) / max(p_sum, 1)
            depth_profile[f"layers_{lo}_{hi - 1}"] = {
                "mean_bits": round(float(mean_bits), 4),
                "hist": _count_hist([k for _, k in items]),
            }
    clean_choices = {k: v for k, v in choices.items()}
    avg_bits_trunk = sum(
        t.params * choices[t.name] for t in spec.trunk() if t.name in choices
    ) / max(trunk_params, 1)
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
        "n_quant_tensors": len(quant_tensors),
        "trunk_params": int(trunk_params),
        "avg_bits_trunk": round(float(avg_bits_trunk), 4),
        "avg_bits_all_quant": round(
            float(data_bytes * 8 / max(sum(t.params for t, _ in quant_tensors), 1)), 4
        ),
        "histogram": {k: hist[k] for k in sorted(hist, key=float)},
        "role_histogram": role_hist,
        "role_mean_bits": {k: round(v, 3) for k, v in sorted(role_mean_bits.items())},
        "depth_profile": depth_profile,
        "predicted_kld_proxy": kld,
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
            "lm_head_target_ok": (head is None)
            or abs(float(choices[head.name]) - head_target) < 1e-9,
            "embed_host_bits": embed_bits,
            "mtp_floor_bits": mtp_bits,
            "allowed_bitrates": list(prior.get("allowed_bits", ALLOWED_BITRATES)),
            "analytic_overhead": analytic_overhead,
            "nonquant_guard_bytes": int(nonquant_guard_bytes),
            "byte_cap_ok": predicted_resident_bytes <= int(round(float(resident_budget_gb) * 1e9)),
        },
        "proxy_source": "measured" if proxy_errors else "prior",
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
        "--target-bpw",
        type=float,
        default=None,
        help="optional explicit trunk target bpw; values >2.5 unlock higher trunk bitrates",
    )
    ap.add_argument(
        "--head-bits",
        type=float,
        default=None,
        help="optional lm_head target (>= prior floor; e.g. 6 or 8)",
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
    proxy = load_proxy_errors(args.proxy_log, adapter=adapter) if args.proxy_log else None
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
    hb = float(args.head_bits) if args.head_bits is not None else head_floor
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
        # achievable under allowed_bits_mid (leaves <=8.44 GB 27B allocations bit-identical).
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
        head_bits=args.head_bits,
        allow_partial_proxy=bool(args.allow_partial_proxy),
        allow_below_floor=bool(args.allow_below_floor),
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
