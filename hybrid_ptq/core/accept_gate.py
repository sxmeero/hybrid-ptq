"""Strict multi-domain + p99.9 + top1 recovery accept gate with alpha-blend fallback."""

from __future__ import annotations

import math
from collections.abc import Callable


def strict_gate(
    before: dict,
    after: dict,
    p99_9_tol: float = 0.02,
    domain_regression_tol: float = 0.0,
    require_all_domains_drop: bool = True,
    require_top1_nonregress: bool = True,
    min_rel_drop: float = 0.0,
) -> dict:
    """Accept only if:
    * pooled mean KLD drops (and meets ``min_rel_drop`` when > 0);
    * pooled p99.9 does not regress more than +p99_9_tol (default +2%);
    * pooled top1 does not regress;
    * every domain mean KLD does not regress (drop by default, or within tolerance);
    * max tail does not blow up (>1.5x or +1.0).
    """
    b_mean = float(before["pooled"]["mean"])
    a_mean = float(after["pooled"]["mean"])
    b_p999 = float(before["pooled"]["p99_9"])
    a_p999 = float(after["pooled"]["p99_9"])
    b_max = float(before["pooled"].get("max", 0.0))
    a_max = float(after["pooled"].get("max", 0.0))
    min_rel_drop_f = float(min_rel_drop)
    if not math.isfinite(min_rel_drop_f) or min_rel_drop_f < 0.0:
        raise ValueError(f"min_rel_drop must be finite and >= 0, got {min_rel_drop!r}")

    def _valid_nonneg(x: float) -> bool:
        return math.isfinite(x) and x >= 0.0

    mean_rel_drop = (
        (b_mean - a_mean) / max(b_mean, 1e-12) if _valid_nonneg(b_mean) else float("nan")
    )
    mean_ok = bool(
        _valid_nonneg(b_mean)
        and _valid_nonneg(a_mean)
        and a_mean < b_mean
        and (min_rel_drop_f <= 0.0 or mean_rel_drop >= min_rel_drop_f)
    )
    p999_ok = bool(
        _valid_nonneg(b_p999)
        and _valid_nonneg(a_p999)
        and a_p999 <= b_p999 * (1.0 + p99_9_tol) + 1e-12
    )
    max_ok = bool(
        _valid_nonneg(b_max) and _valid_nonneg(a_max) and a_max <= max(b_max * 1.5, b_max + 1.0)
    )

    tb = before["pooled"].get("top1")
    ta = after["pooled"].get("top1")
    if tb is not None and ta is not None:
        tb_f, ta_f = float(tb), float(ta)
        top1_delta = (ta_f - tb_f) if (math.isfinite(tb_f) and math.isfinite(ta_f)) else None
    else:
        top1_delta = None
    if require_top1_nonregress and tb is not None:
        top1_ok = bool(top1_delta is not None and top1_delta >= -1e-9)
    else:
        top1_ok = True

    domain_detail = {}
    before_domains = before.get("domains") or {}
    if not before_domains:
        domain_ok = False
        all_dropped = False
    else:
        domain_ok = True
        all_dropped = True
    for d, st in before_domains.items():
        if d not in after.get("domains", {}):
            domain_detail[d] = {"before": st.get("mean"), "after": None, "ok": False}
            domain_ok = False
            all_dropped = False
            continue
        bm = float(st["mean"])
        am = float(after["domains"][d]["mean"])
        both_ok = _valid_nonneg(bm) and _valid_nonneg(am)
        if require_all_domains_drop:
            ok = bool(both_ok and am < bm)
        else:
            ok = bool(both_ok and am <= bm * (1.0 + domain_regression_tol) + 1e-12)
        dropped = bool(both_ok and am < bm)
        all_dropped = all_dropped and dropped
        domain_detail[d] = {"before": bm, "after": am, "ok": ok, "dropped": dropped}
        domain_ok = domain_ok and ok

    passed = bool(mean_ok and p999_ok and max_ok and domain_ok and top1_ok)
    return {
        "passed": passed,
        "mean_before": b_mean,
        "mean_after": a_mean,
        "mean_rel_drop": mean_rel_drop,
        "min_rel_drop": min_rel_drop_f,
        "p99_9_before": b_p999,
        "p99_9_after": a_p999,
        "p99_9_rel_change": (a_p999 - b_p999) / max(b_p999, 1e-12),
        "max_before": b_max,
        "max_after": a_max,
        "top1_before": tb,
        "top1_after": ta,
        "top1_delta": top1_delta,
        "domain_detail": domain_detail,
        "checks": {
            "mean_ok": mean_ok,
            "p99_9_ok": p999_ok,
            "max_ok": max_ok,
            "top1_ok": top1_ok,
            "domain_ok": domain_ok,
            "all_domains_dropped": all_dropped,
        },
        "p99_9_tol": float(p99_9_tol),
        "domain_regression_tol": float(domain_regression_tol),
        "require_all_domains_drop": bool(require_all_domains_drop),
    }


def blend_params(orig: dict, trained: dict, alpha: float) -> dict:
    """orig + alpha * (trained - orig), elementwise per parameter dict."""
    out = {}
    for group in ("svh", "suh_mult", "norms"):
        g = {}
        for k, t in trained.get(group, {}).items():
            if k in orig.get(group, {}):
                o = orig[group][k].float()
                tv = t.float()
                g[k] = (o + float(alpha) * (tv - o)).to(t.dtype)
            else:
                g[k] = t.clone()
        out[group] = g
    return out


def select_alpha_with_fallback(
    eval_fn: Callable[[], dict],
    apply_fn: Callable[[dict], None],
    orig_params: dict,
    trained_params: dict,
    before_eval: dict,
    alphas: tuple[float, ...] = (1.0, 0.75, 0.5),
    gate_kwargs: dict | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> dict:
    """Evaluate trained params at each alpha (full step first, then blends); accept first passing.

    Returns {selected_alpha, selected_params, evaluations: [...], gate, passed}.  Leaves the
    selected params applied via apply_fn.  If none pass, restores ``orig_params`` via ``apply_fn``
    and returns passed=False.
    """
    if not alphas:
        raise ValueError("select_alpha_with_fallback requires non-empty alphas")
    gate_kwargs = gate_kwargs or {}
    evaluations = []
    selected = None
    for alpha in alphas:
        params = blend_params(orig_params, trained_params, alpha)
        apply_fn(params)
        after = eval_fn()
        gate = strict_gate(before_eval, after, **gate_kwargs)
        evaluations.append({"alpha": float(alpha), "after": after, "gate": gate})
        if log_fn:
            p = after["pooled"]
            log_fn(
                f"alpha={alpha}: pooled mean={p['mean']:.5f} p99.9={p['p99_9']:.5f} "
                f"top1={p.get('top1')} -> gate={gate['passed']} "
                f"(mean_rel_drop={gate['mean_rel_drop']:+.4f}, "
                f"p99.9_rel={gate['p99_9_rel_change']:+.4f}, "
                f"all_domains_dropped={gate['checks']['all_domains_dropped']})"
            )
        if gate["passed"] and selected is None:
            selected = (float(alpha), params, after, gate)
            # first passing in priority order wins (full step > 0.75 > 0.5)
            break
    if selected is None:
        alpha = float(alphas[0])
        params = blend_params(orig_params, trained_params, alpha)
        apply_fn(orig_params)
        return {
            "passed": False,
            "selected_alpha": alpha,
            "selected_params": params,
            "selected_after": evaluations[0]["after"] if evaluations else None,
            "gate": evaluations[0]["gate"] if evaluations else None,
            "evaluations": evaluations,
        }
    alpha, params, after, gate = selected
    apply_fn(params)
    return {
        "passed": True,
        "selected_alpha": alpha,
        "selected_params": params,
        "selected_after": after,
        "gate": gate,
        "evaluations": evaluations,
    }
