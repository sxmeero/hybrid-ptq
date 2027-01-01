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


def _tensor_cost(err: float, eb: float, q: float) -> float:
    err = max(float(err), 0.0)
    return float(eb * ((err / max(eb, 1e-12)) ** float(q)))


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


def _options_signature(t: TensorSpec):
    return tuple((float(o.bits), int(o.data_bytes), round(float(o.cost), 15)) for o in t.options)


def _group_tensors(layer: LayerSpec):
    """Group tensors with identical option profiles (e.g. 256 identical routed experts)."""
    groups = []
    seen: dict[tuple, int] = {}
    for t in layer.tensors:
        sig = _options_signature(t)
        if sig in seen:
            groups[seen[sig]][0].append(t)
        else:
            seen[sig] = len(groups)
            groups.append(([t], list(t.options)))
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
    out: dict[str, float] = {}
    for (tensors, _opts), gch in zip(groups, compact, strict=False):
        idx = 0
        for bits, count in gch:
            for t in tensors[idx : idx + int(count)]:
                out[t.name] = float(bits)
            idx += int(count)
        assert idx == len(tensors)
    return out


def _layer_frontier(layer: LayerSpec, bucket: int):
    groups = _group_tensors(layer)
    states: dict[int, tuple[float, tuple]] = {0: (0.0, ())}
    for tensors, opts in groups:
        gf = _group_frontier(tensors, opts)
        new_states: dict[int, tuple[float, tuple]] = {}
        for b0, (x0, ch0) in states.items():
            for b1, x1, gch in gf:
                b = b0 + b1
                x = x0 + x1
                prev = new_states.get(b)
                if prev is None or x < prev[0] - 1e-18:
                    new_states[b] = (x, ch0 + (gch,))
        # prune exact Pareto frontier after each group (cost is additive within a layer)
        states = {}
        best = float("inf")
        for b in sorted(new_states):
            x, ch = new_states[b]
            if x < best - 1e-15:
                states[b] = (x, ch)
                best = x
    # round layer bytes up to bucket units; keep the min-cost option per rounded bucket
    fr: list[tuple[int, float, tuple]] = []
    seen: dict[int, tuple[float, tuple]] = {}
    for bytes_exact, (xl, ch) in states.items():
        fb = max(1, (bytes_exact + bucket - 1) // bucket)
        prev = seen.get(fb)
        if prev is None or xl < prev[0] - 1e-18:
            seen[fb] = (xl, ch)
    # keep strictly decreasing cost across increasing fb
    best = float("inf")
    for fb in sorted(seen):
        xl, ch = seen[fb]
        if xl < best - 1e-15:
            fr.append((fb, xl, ch))
            best = xl
    return fr, groups


def _allocate_dp(
    layers: list[LayerSpec],
    data_budget_bytes: int,
    max_buckets: int = 4096,
) -> tuple[dict[str, float], int, float]:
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
) -> list[float]:
    if is_head:
        head_floor = float(prior.get("floors", {}).get("head_bits", 6.0))
        target = head_floor if head_target is None else float(head_target)
        if target < head_floor - 1e-9:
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
        allowed = _resolve_allowed(prior, li, False, True, head_target=head_target)
        assert allowed[0] >= head_floor - 1e-9, "lm_head floor invariant violated"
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


def compile_allocation(
    spec,
    prior: dict,
    resident_budget_gb: float = 8.44,
    proxy_errors: dict[str, dict] | None = None,
    adapter=None,
    safety_margin_gb: float = 0.002,
    allowed_bits_trunk: list[float] | None = None,
    head_bits: float | None = None,
) -> dict:
    """Solve the global DP and return allocation dict + recipe YAML + floor checks."""
    floors = prior.get("floors", {})
    head_floor = float(floors.get("head_bits", 6.0))
    head_target = head_floor if head_bits is None else float(head_bits)
    embed_bits = float(floors.get("embed_bits", 16.0))
    mtp_bits = float(floors.get("mtp_bits", 5.0))
    vision_bits = float(floors.get("vision_bits", 6.0))
    if head_floor < 6.0 - 1e-9:
        raise ValueError(f"prior lm_head floor {head_floor} violates hard >=6-bit invariant")
    if head_target < head_floor - 1e-9:
        raise ValueError(f"lm_head target {head_target} below prior floor {head_floor}")
    if head_target not in ALLOWED_BITRATES:
        raise ValueError(f"lm_head target {head_target} not in allowed EXL3 bitrates")
    allowed_head = floors.get("allowed_bits_head") or prior.get("allowed_bits_head")
    if allowed_head and float(head_target) not in {float(x) for x in allowed_head}:
        raise ValueError(f"lm_head target {head_target} not in allowed head targets {allowed_head}")
    if abs(embed_bits - 16.0) > 1e-9:
        raise ValueError(f"prior embed bits {embed_bits} violates host BF16 (-eb 16) invariant")
    if mtp_bits < 5.0 - 1e-9:
        raise ValueError(f"prior MTP floor {mtp_bits} violates hard >=5-bit invariant")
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

    layers = build_layers(
        spec,
        prior,
        proxy_errors,
        adapter=adapter,
        allowed_bits_trunk=allowed_bits_trunk,
        head_bits=head_target,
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
        hk = float(choices[head.name])
        if hk < head_floor - 1e-9:
            raise AssertionError(f"lm_head K={hk} violates >= {head_floor} floor")
        if abs(hk - head_target) > 1e-9:
            raise AssertionError(f"lm_head K={hk} != target {head_target}")
        if head.name not in choices:
            raise AssertionError("lm_head not inside DP choices")
    for k, v in choices.items():
        if float(v) not in ALLOWED_BITRATES and float(v) not in prior.get(
            "allowed_bits", ALLOWED_BITRATES
        ):
            raise AssertionError(f"{k}: bitrate {v} not allowed")
    if predicted_resident_bytes > int(round(float(resident_budget_gb) * 1e9)):
        raise AssertionError(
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
    args = ap.parse_args(argv)

    from ..adapters import get_adapter, load_prior
    from ..adapters.qwen3_hybrid import build_qwen38_27b_spec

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
        spec = adapter.load_model_spec(args.model_dir, allow_geometry_fallback=True)
    prior_path = (
        Path(args.prior)
        if args.prior
        else (Path(__file__).resolve().parents[1] / "priors" / adapter.prior_filename)
    )
    prior = load_prior(prior_path)
    proxy = load_proxy_errors(args.proxy_log, adapter=adapter) if args.proxy_log else None
    budget_gb = args.resident_budget_gb
    trunk_allowed = None
    bm = prior.get("byte_model", {})
    analytic = str(bm.get("overhead_mode", "flat")) == "analytic_suh_svh"
    marker = int(bm.get("marker_bytes_per_tensor", 4 if analytic else 0))
    trunk = spec.trunk()
    head = spec.head()
    if analytic:
        overhead = sum((int(t.shape[0]) + int(t.shape[1])) * 2 + marker for t in trunk)
        if head is not None:
            overhead += (int(head.shape[0]) + int(head.shape[1])) * 2 + marker
    else:
        overhead = len(trunk) * int(bm.get("overhead_per_tensor_bytes", 165193)) + int(
            bm.get("head_overhead_bytes", 506884)
        )
    nonquant = 0
    if bm.get("include_nonquant_guards", False):
        for t in spec.tensors:
            if (
                t.is_embed
                or t.is_head
                or t.is_mtp
                or t.is_vision
                or t.is_sidecar
                or t.is_quantizable_linear
            ):
                continue
            nonquant += t.guard_storage_bytes()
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
    )
    Path(args.out_recipe).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_recipe).write_text(res["recipe_yaml"], encoding="utf-8")
    Path(args.out_json).write_text(json.dumps(res["allocation"], indent=1), encoding="utf-8")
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
