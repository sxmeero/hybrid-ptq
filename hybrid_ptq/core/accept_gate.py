"""Strict multi-domain + p99.9 + top1 recovery accept gate and Lockbox Cluster-Bootstrap Gate v2."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np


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
    p99_9_tol_f = float(p99_9_tol)
    if not math.isfinite(p99_9_tol_f) or p99_9_tol_f < 0.0:
        raise ValueError(f"p99_9_tol must be finite and >= 0, got {p99_9_tol!r}")
    domain_reg_tol_f = float(domain_regression_tol)
    if not math.isfinite(domain_reg_tol_f) or domain_reg_tol_f < 0.0:
        raise ValueError(
            f"domain_regression_tol must be finite and >= 0, got {domain_regression_tol!r}"
        )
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


def _require_non_bool_int(value: Any, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    out = int(value)
    if min_value is not None and out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {out}")
    return out


def _require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a float, got {value!r}")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a float, got {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _normalize_doc_list(
    docs: Sequence[dict[str, Any]],
    label: str,
) -> dict[str, dict[str, Any]]:
    if not isinstance(docs, Sequence) or isinstance(docs, (str, bytes)) or len(docs) == 0:
        raise ValueError(f"{label} must be a non-empty sequence of document dicts")
    out: dict[str, dict[str, Any]] = {}
    for idx, entry in enumerate(docs):
        if not isinstance(entry, dict):
            raise ValueError(f"{label}[{idx}] must be a dict, got {type(entry).__name__}")
        doc_id = entry.get("doc_id")
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError(f"{label}[{idx}].doc_id must be a non-empty string, got {doc_id!r}")
        if doc_id in out:
            raise ValueError(f"Duplicate doc_id {doc_id!r} in {label}")
        domain = entry.get("domain")
        if not isinstance(domain, str) or not domain.strip():
            raise ValueError(f"{label}[{idx}].domain must be a non-empty string, got {domain!r}")
        tokens = _require_non_bool_int(entry.get("tokens"), f"{label}[{idx}].tokens", min_value=1)

        if "kl_sum" in entry and entry["kl_sum"] is not None:
            kl_sum = _require_finite_float(entry["kl_sum"], f"{label}[{idx}].kl_sum")
            if kl_sum < 0.0:
                raise ValueError(f"{label}[{idx}].kl_sum must be >= 0, got {kl_sum}")
        elif "kl_mean" in entry and entry["kl_mean"] is not None:
            kl_mean = _require_finite_float(entry["kl_mean"], f"{label}[{idx}].kl_mean")
            if kl_mean < 0.0:
                raise ValueError(f"{label}[{idx}].kl_mean must be >= 0, got {kl_mean}")
            kl_sum = kl_mean * float(tokens)
            if not math.isfinite(kl_sum):
                raise ValueError(f"{label}[{idx}].kl_mean * tokens overflowed")
        else:
            raise ValueError(f"{label}[{idx}] ({doc_id!r}) must define 'kl_sum' or 'kl_mean'")

        has_is_long = "is_long" in entry and entry["is_long"] is not None
        if has_is_long:
            raw_long = entry["is_long"]
            if not isinstance(raw_long, (bool, np.bool_)):
                raise ValueError(f"{label}[{idx}].is_long must be a bool, got {raw_long!r}")
            is_long = bool(raw_long)
        else:
            is_long = False

        raw_hash = entry.get("content_sha256")
        content_sha256 = (
            raw_hash.strip() if isinstance(raw_hash, str) and raw_hash.strip() else None
        )

        out[doc_id] = {
            "doc_id": doc_id,
            "domain": domain,
            "tokens": tokens,
            "kl_sum": kl_sum,
            "has_is_long": has_is_long,
            "is_long": is_long,
            "content_sha256": content_sha256,
        }
    return out


def _validate_paired_docs(
    docs_before: Sequence[dict[str, Any]],
    docs_after: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Validate and align paired before/after document KL records deterministically."""
    before_map = _normalize_doc_list(docs_before, "docs_before")
    after_map = _normalize_doc_list(docs_after, "docs_after")

    before_ids = set(before_map.keys())
    after_ids = set(after_map.keys())
    if len(before_map) != len(after_map) or before_ids != after_ids:
        missing = sorted(before_ids - after_ids)[:5]
        extra = sorted(after_ids - before_ids)[:5]
        raise ValueError(
            "docs_before and docs_after must contain the exact same doc_id set "
            f"(before={len(before_map)}, after={len(after_map)}, "
            f"missing_in_after={missing}, extra_in_after={extra})"
        )

    paired_keys = sorted(
        before_ids,
        key=lambda doc_id: (before_map[doc_id]["domain"], doc_id),
    )

    domains: list[str] = []
    tokens = np.empty(len(paired_keys), dtype=np.int64)
    b_sums = np.empty(len(paired_keys), dtype=np.float64)
    a_sums = np.empty(len(paired_keys), dtype=np.float64)
    is_long = np.zeros(len(paired_keys), dtype=bool)

    for i, doc_id in enumerate(paired_keys):
        b = before_map[doc_id]
        a = after_map[doc_id]
        if b["domain"] != a["domain"]:
            raise ValueError(
                f"Domain mismatch for doc_id={doc_id!r}: "
                f"before={b['domain']!r}, after={a['domain']!r}"
            )
        if b["tokens"] != a["tokens"]:
            raise ValueError(
                f"Token count mismatch for doc_id={doc_id!r}: "
                f"before={b['tokens']}, after={a['tokens']}"
            )
        if b["has_is_long"] and a["has_is_long"] and b["is_long"] != a["is_long"]:
            raise ValueError(
                f"is_long mismatch for doc_id={doc_id!r}: "
                f"before={b['is_long']}, after={a['is_long']}"
            )
        domains.append(b["domain"])
        tokens[i] = b["tokens"]
        b_sums[i] = b["kl_sum"]
        a_sums[i] = a["kl_sum"]
        is_long[i] = b["is_long"] if b["has_is_long"] else a["is_long"]

    return {
        "doc_ids": paired_keys,
        "domains": domains,
        "tokens": tokens,
        "b_sums": b_sums,
        "a_sums": a_sums,
        "is_long": is_long,
    }


def _ratio_of_means_point(b_sum: float, a_sum: float, tok_sum: int) -> tuple[float, float, float]:
    b_mean = b_sum / float(tok_sum)
    a_mean = a_sum / float(tok_sum)
    rel_change = (a_mean - b_mean) / max(b_mean, 1e-12)
    return b_mean, a_mean, rel_change


def holm_bonferroni_adjust(p_values: Sequence[float], alpha: float = 0.05) -> dict[str, Any]:
    """Compute exact step-down Holm-Bonferroni adjusted p-values and rejection flags."""
    alpha_f = _require_finite_float(alpha, "alpha")
    if not (0.0 < alpha_f < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha_f}")
    if isinstance(p_values, (str, bytes)) or not isinstance(p_values, Sequence):
        raise ValueError("p_values must be a non-empty sequence of floats")
    m = len(p_values)
    if m < 1:
        raise ValueError("p_values must be non-empty")

    raw: list[float] = []
    for i, val in enumerate(p_values):
        p = _require_finite_float(val, f"p_values[{i}]")
        if p < 0.0 or p > 1.0:
            raise ValueError(f"p_values[{i}] must be in [0, 1], got {p}")
        raw.append(p)

    order = sorted(range(m), key=lambda i: raw[i])
    adj_sorted = [0.0] * m
    for k in range(m):
        adj = min(1.0, float(m - k) * raw[order[k]])
        if k > 0:
            adj = max(adj, adj_sorted[k - 1])
        adj_sorted[k] = adj

    adjusted = [0.0] * m
    for k, orig_idx in enumerate(order):
        adjusted[orig_idx] = adj_sorted[k]
    rejected = [bool(p < alpha_f) for p in adjusted]

    return {
        "m": m,
        "alpha": alpha_f,
        "raw_p_values": raw,
        "adjusted_p_values": adjusted,
        "rejected": rejected,
    }


def stratified_cluster_bootstrap(
    docs_before: Sequence[dict[str, Any]],
    docs_after: Sequence[dict[str, Any]],
    *,
    n_boot: int = 10_000,
    seed: int = 1234,
    alpha: float = 0.05,
    n_finalists: int = 1,
) -> dict[str, Any]:
    """Run vectorized stratified paired document cluster bootstrap over token-weighted KLD."""
    n_boot_i = _require_non_bool_int(n_boot, "n_boot", min_value=100)
    seed_i = _require_non_bool_int(seed, "seed")
    alpha_f = _require_finite_float(alpha, "alpha")
    if not (0.0 < alpha_f < 0.5):
        raise ValueError(f"alpha must be in (0, 0.5), got {alpha_f}")
    n_finalists_i = _require_non_bool_int(n_finalists, "n_finalists", min_value=1)
    alpha_eff = alpha_f / float(n_finalists_i)

    paired = _validate_paired_docs(docs_before, docs_after)
    dom_list: list[str] = paired["domains"]
    tokens: np.ndarray = paired["tokens"]
    b_sums: np.ndarray = paired["b_sums"]
    a_sums: np.ndarray = paired["a_sums"]
    is_long: np.ndarray = paired["is_long"]

    stratum_indices: dict[str, list[int]] = {}
    for i, dom in enumerate(dom_list):
        stratum_indices.setdefault(dom, []).append(i)
    ordered_domains = sorted(stratum_indices.keys())

    rng = np.random.default_rng(seed_i)
    b_pool = np.zeros(n_boot_i, dtype=np.float64)
    a_pool = np.zeros(n_boot_i, dtype=np.float64)
    t_pool = np.zeros(n_boot_i, dtype=np.float64)

    has_long = bool(np.any(is_long))
    if has_long:
        b_long = np.zeros(n_boot_i, dtype=np.float64)
        a_long = np.zeros(n_boot_i, dtype=np.float64)
        t_long = np.zeros(n_boot_i, dtype=np.float64)
    else:
        b_long = a_long = t_long = None

    domains_out: dict[str, dict[str, Any]] = {}
    for dom in ordered_domains:
        idx_arr = np.asarray(stratum_indices[dom], dtype=np.int64)
        n_d = int(idx_arr.shape[0])
        b_d_vals = b_sums[idx_arr]
        a_d_vals = a_sums[idx_arr]
        t_d_vals = tokens[idx_arr].astype(np.float64)
        long_d_mask = is_long[idx_arr]
        dom_has_long = bool(np.any(long_d_mask))

        if dom_has_long:
            b_ld_vals = np.where(long_d_mask, b_d_vals, 0.0)
            a_ld_vals = np.where(long_d_mask, a_d_vals, 0.0)
            t_ld_vals = np.where(long_d_mask, t_d_vals, 0.0)
        else:
            b_ld_vals = a_ld_vals = t_ld_vals = None

        b_d_boot = np.empty(n_boot_i, dtype=np.float64)
        a_d_boot = np.empty(n_boot_i, dtype=np.float64)
        t_d_boot = np.empty(n_boot_i, dtype=np.float64)

        chunk_size = (
            n_boot_i if n_boot_i * n_d <= 5_000_000 else max(1, min(2000, 5_000_000 // n_d))
        )
        for start in range(0, n_boot_i, chunk_size):
            end = min(n_boot_i, start + chunk_size)
            c = end - start
            draws = rng.integers(0, n_d, size=(c, n_d))
            b_chunk = b_d_vals[draws].sum(axis=1)
            a_chunk = a_d_vals[draws].sum(axis=1)
            t_chunk = t_d_vals[draws].sum(axis=1)
            b_d_boot[start:end] = b_chunk
            a_d_boot[start:end] = a_chunk
            t_d_boot[start:end] = t_chunk
            b_pool[start:end] += b_chunk
            a_pool[start:end] += a_chunk
            t_pool[start:end] += t_chunk
            if dom_has_long and b_long is not None and a_long is not None and t_long is not None:
                b_long[start:end] += b_ld_vals[draws].sum(axis=1)
                a_long[start:end] += a_ld_vals[draws].sum(axis=1)
                t_long[start:end] += t_ld_vals[draws].sum(axis=1)

        if np.any(t_d_boot <= 0.0):
            raise RuntimeError(f"Bootstrap produced non-positive token sum in domain {dom!r}")
        rel_d = (a_d_boot - b_d_boot) / np.maximum(b_d_boot, 1e-12)
        d_tok_sum = int(tokens[idx_arr].sum())
        d_b_mean, d_a_mean, d_rel = _ratio_of_means_point(
            float(b_d_vals.sum()), float(a_d_vals.sum()), d_tok_sum
        )
        d_lower_2s = float(np.quantile(rel_d, alpha_f / 2.0))
        d_upper_2s = float(np.quantile(rel_d, 1.0 - alpha_f / 2.0))
        domains_out[dom] = {
            "n_docs": n_d,
            "tokens": d_tok_sum,
            "before_mean": d_b_mean,
            "after_mean": d_a_mean,
            "point_rel_change": d_rel,
            "rel_drop": -d_rel,
            "upper_95_ci": float(np.quantile(rel_d, 1.0 - alpha_f)),
            "lower_95_ci": float(np.quantile(rel_d, alpha_f)),
            "ci_two_sided": [d_lower_2s, d_upper_2s],
            "p_value": float((np.sum(rel_d >= 0.0) + 1.0) / (n_boot_i + 1.0)),
        }

    if np.any(t_pool <= 0.0):
        raise RuntimeError("Bootstrap produced non-positive pooled token sum")
    rel_pool = (a_pool - b_pool) / np.maximum(b_pool, 1e-12)
    total_tokens = int(tokens.sum())
    total_docs = int(tokens.shape[0])
    p_b_mean, p_a_mean, p_rel = _ratio_of_means_point(
        float(b_sums.sum()), float(a_sums.sum()), total_tokens
    )
    pool_lower_2s = float(np.quantile(rel_pool, alpha_eff / 2.0))
    pool_upper_2s = float(np.quantile(rel_pool, 1.0 - alpha_eff / 2.0))
    pooled_out = {
        "n_docs": total_docs,
        "tokens": total_tokens,
        "before_mean": p_b_mean,
        "after_mean": p_a_mean,
        "point_rel_change": p_rel,
        "rel_change": p_rel,
        "rel_drop": -p_rel,
        "upper_ci": float(np.quantile(rel_pool, 1.0 - alpha_eff)),
        "lower_ci_2sided": pool_lower_2s,
        "upper_ci_2sided": pool_upper_2s,
        "ci_two_sided": [pool_lower_2s, pool_upper_2s],
        "p_value": float((np.sum(rel_pool >= 0.0) + 1.0) / (n_boot_i + 1.0)),
    }

    long_out: dict[str, Any] | None = None
    if has_long and b_long is not None and a_long is not None and t_long is not None:
        long_tok_sum = int(tokens[is_long].sum())
        l_b_mean, l_a_mean, l_rel = _ratio_of_means_point(
            float(b_sums[is_long].sum()), float(a_sums[is_long].sum()), long_tok_sum
        )
        valid_long = t_long > 0.0
        n_valid_long = int(np.sum(valid_long))
        if n_valid_long > 0:
            rel_long = (a_long[valid_long] - b_long[valid_long]) / np.maximum(
                b_long[valid_long], 1e-12
            )
            l_upper_95 = float(np.quantile(rel_long, 1.0 - alpha_f))
            l_lower_95 = float(np.quantile(rel_long, alpha_f))
            l_lower_2s = float(np.quantile(rel_long, alpha_f / 2.0))
            l_upper_2s = float(np.quantile(rel_long, 1.0 - alpha_f / 2.0))
            l_p_val = float((np.sum(rel_long >= 0.0) + 1.0) / (n_valid_long + 1.0))
        else:
            l_upper_95 = l_lower_95 = l_lower_2s = l_upper_2s = l_p_val = float("nan")
        long_out = {
            "n_docs": int(np.sum(is_long)),
            "tokens": long_tok_sum,
            "before_mean": l_b_mean,
            "after_mean": l_a_mean,
            "point_rel_change": l_rel,
            "rel_drop": -l_rel,
            "upper_95_ci": l_upper_95,
            "lower_95_ci": l_lower_95,
            "ci_two_sided": [l_lower_2s, l_upper_2s],
            "p_value": l_p_val,
            "valid_boot_draws": n_valid_long,
        }

    return {
        "pooled": pooled_out,
        "domains": domains_out,
        "long_subset": long_out,
        "n_docs": total_docs,
        "total_tokens": total_tokens,
        "n_boot": n_boot_i,
        "seed": seed_i,
        "alpha": alpha_f,
        "n_finalists": n_finalists_i,
        "alpha_eff": alpha_eff,
    }


def lockbox_gate_v2(
    docs_before: Sequence[dict[str, Any]],
    docs_after: Sequence[dict[str, Any]],
    *,
    before_pooled_p999: float,
    after_pooled_p999: float,
    n_boot: int = 10_000,
    seed: int = 1234,
    alpha: float = 0.05,
    n_finalists: int = 1,
    min_rel_drop: float = 0.005,
    max_p999_rel_change: float = 0.02,
    max_domain_point_reg: float = 0.005,
    max_domain_upper_ci: float = 0.05,
    min_docs: int = 1,
    require_long_drop: bool = False,
    require_all_domains_drop: bool = False,
) -> dict[str, Any]:
    """Evaluate Lockbox Cluster-Bootstrap Gate v2 over paired document KL records."""
    min_rel_drop_f = _require_finite_float(min_rel_drop, "min_rel_drop")
    if min_rel_drop_f < 0.0:
        raise ValueError(f"min_rel_drop must be >= 0, got {min_rel_drop_f}")
    max_p999_f = _require_finite_float(max_p999_rel_change, "max_p999_rel_change")
    max_dom_pt_f = _require_finite_float(max_domain_point_reg, "max_domain_point_reg")
    max_dom_ci_f = _require_finite_float(max_domain_upper_ci, "max_domain_upper_ci")
    min_docs_i = _require_non_bool_int(min_docs, "min_docs", min_value=1)

    boot = stratified_cluster_bootstrap(
        docs_before,
        docs_after,
        n_boot=n_boot,
        seed=seed,
        alpha=alpha,
        n_finalists=n_finalists,
    )

    b_p999 = float("nan") if isinstance(before_pooled_p999, bool) else float(before_pooled_p999)
    a_p999 = float("nan") if isinstance(after_pooled_p999, bool) else float(after_pooled_p999)
    p999_valid = math.isfinite(b_p999) and b_p999 >= 0.0 and math.isfinite(a_p999) and a_p999 >= 0.0
    p999_rel_change = (a_p999 - b_p999) / max(b_p999, 1e-12) if p999_valid else float("nan")

    if require_all_domains_drop:
        domain_point_ok = bool(all(st["point_rel_change"] < 0.0 for st in boot["domains"].values()))
    else:
        domain_point_ok = bool(
            all(st["point_rel_change"] <= max_dom_pt_f + 1e-12 for st in boot["domains"].values())
        )
    checks: dict[str, bool] = {
        "min_docs_ok": bool(boot["n_docs"] >= min_docs_i),
        "pooled_ci_ok": bool(boot["pooled"]["upper_ci"] < 0.0),
        "pooled_rel_drop_ok": bool(boot["pooled"]["rel_drop"] >= min_rel_drop_f),
        "p99_9_ok": bool(p999_valid and p999_rel_change <= max_p999_f + 1e-12),
        "domain_point_ok": domain_point_ok,
        "domain_upper_ci_ok": bool(
            all(st["upper_95_ci"] <= max_dom_ci_f + 1e-12 for st in boot["domains"].values())
        ),
    }
    if require_long_drop:
        long_sub = boot["long_subset"]
        checks["long_subset_ok"] = bool(long_sub is not None and long_sub["point_rel_change"] < 0.0)

    return {
        "passed": bool(all(checks.values())),
        "checks": checks,
        "bootstrap": boot,
        "p99_9_before": b_p999,
        "p99_9_after": a_p999,
        "p99_9_rel_change": p999_rel_change,
        "thresholds": {
            "alpha": float(alpha),
            "n_finalists": int(n_finalists),
            "alpha_eff": boot["alpha_eff"],
            "min_rel_drop": min_rel_drop_f,
            "max_p999_rel_change": max_p999_f,
            "max_domain_point_reg": max_dom_pt_f,
            "max_domain_upper_ci": max_dom_ci_f,
            "min_docs": min_docs_i,
            "require_long_drop": bool(require_long_drop),
            "require_all_domains_drop": bool(require_all_domains_drop),
        },
    }


def select_winner_then_lockbox(
    selection_candidates: list[dict[str, Any]],
    selection_docs_before: list[dict[str, Any]],
    lockbox_docs_before: list[dict[str, Any]],
    evaluate_lockbox_fn: Callable[[dict[str, Any]], tuple[list[dict[str, Any]], float]],
    *,
    before_lockbox_p999: float,
    lockbox_kwargs: dict[str, Any] | None = None,
    max_finalists: int = 1,
) -> dict[str, Any]:
    """Select finalist(s) strictly on the Selection split, then evaluate on disjoint Lockbox."""
    if not selection_candidates:
        raise ValueError("selection_candidates must be non-empty")
    max_finalists_i = _require_non_bool_int(max_finalists, "max_finalists", min_value=1)

    sel_before_map = _normalize_doc_list(selection_docs_before, "selection_docs_before")
    lock_before_map = _normalize_doc_list(lockbox_docs_before, "lockbox_docs_before")

    overlap = sorted(set(sel_before_map.keys()) & set(lock_before_map.keys()))
    if overlap:
        raise ValueError(
            f"Selection and Lockbox splits must be strictly disjoint "
            f"({len(overlap)} overlapping doc_id(s), e.g. {overlap[:5]})"
        )
    sel_hashes = {
        entry["content_sha256"]
        for entry in sel_before_map.values()
        if entry.get("content_sha256") is not None
    }
    lock_hashes = {
        entry["content_sha256"]
        for entry in lock_before_map.values()
        if entry.get("content_sha256") is not None
    }
    hash_overlap = sorted(sel_hashes & lock_hashes)
    if hash_overlap:
        raise ValueError(
            f"Selection and Lockbox splits must be strictly disjoint by content "
            f"({len(hash_overlap)} overlapping content_sha256 fingerprint(s), "
            f"e.g. {hash_overlap[:3]})"
        )

    ranking: list[dict[str, Any]] = []
    any_has_selection_gate = False
    for idx, cand in enumerate(selection_candidates):
        if not isinstance(cand, dict) or "selection_docs_after" not in cand:
            raise ValueError(
                f"selection_candidates[{idx}] must be a dict containing 'selection_docs_after'"
            )
        label = str(cand.get("label") or cand.get("name") or f"candidate_{idx}")
        paired = _validate_paired_docs(selection_docs_before, cand["selection_docs_after"])
        total_tok = int(paired["tokens"].sum())
        b_mean, a_mean, rel_change = _ratio_of_means_point(
            float(paired["b_sums"].sum()), float(paired["a_sums"].sum()), total_tok
        )
        sel_gate = cand.get("selection_gate")
        sel_gate_passed: bool | None = None
        if isinstance(sel_gate, Mapping) and "passed" in sel_gate:
            any_has_selection_gate = True
            sel_gate_passed = bool(sel_gate["passed"])
        ranking.append(
            {
                "index": idx,
                "label": label,
                "before_mean": b_mean,
                "after_mean": a_mean,
                "rel_change": rel_change,
                "rel_drop": -rel_change,
                "selection_gate_passed": sel_gate_passed,
            }
        )

    ranking.sort(key=lambda r: (-r["rel_drop"], r["label"], r["index"]))
    if any_has_selection_gate:
        eligible = [r for r in ranking if r["selection_gate_passed"] is not False]
    else:
        eligible = list(ranking)

    if not eligible:
        top = ranking[0]
        return {
            "passed": False,
            "reason": "no_candidates_passed_selection_gate",
            "selected_winner": {
                "index": top["index"],
                "label": top["label"],
                "before_mean": top["before_mean"],
                "after_mean": top["after_mean"],
                "selection_rel_change": top["rel_change"],
                "selection_rel_drop": top["rel_drop"],
            },
            "n_finalists": 0,
            "holm": None,
            "lockbox_gate": None,
            "finalist_results": [],
            "selection_ranking": ranking,
        }

    n_finalists = min(max_finalists_i, len(eligible))
    finalist_ranks = eligible[:n_finalists]

    lk = dict(lockbox_kwargs or {})
    if "n_finalists" in lk:
        existing_nf = _require_non_bool_int(
            lk.pop("n_finalists"), "lockbox_kwargs['n_finalists']", min_value=1
        )
        if existing_nf != n_finalists:
            raise ValueError(
                f"lockbox_kwargs['n_finalists'] ({existing_nf}) does not match "
                f"selected finalist count ({n_finalists})"
            )

    alpha_holm = _require_finite_float(lk.get("alpha", 0.05), "alpha")
    finalist_results: list[dict[str, Any]] = []
    for fr in finalist_ranks:
        cand = selection_candidates[fr["index"]]
        lockbox_docs_after, after_p999 = evaluate_lockbox_fn(cand)
        gate = lockbox_gate_v2(
            lockbox_docs_before,
            lockbox_docs_after,
            before_pooled_p999=before_lockbox_p999,
            after_pooled_p999=after_p999,
            n_finalists=n_finalists,
            **lk,
        )
        finalist_results.append(
            {
                "index": fr["index"],
                "label": fr["label"],
                "selection_rel_drop": fr["rel_drop"],
                "gate": gate,
            }
        )

    raw_ps = [fr["gate"]["bootstrap"]["pooled"]["p_value"] for fr in finalist_results]
    holm = holm_bonferroni_adjust(raw_ps, alpha=alpha_holm)

    if n_finalists == 1:
        finalist_passed = [bool(finalist_results[0]["gate"]["passed"])]
        primary_idx = 0
    else:
        finalist_passed = [
            bool(fr["gate"]["passed"] and holm["rejected"][i])
            for i, fr in enumerate(finalist_results)
        ]
        passing_indices = [i for i, ok in enumerate(finalist_passed) if ok]
        primary_idx = passing_indices[0] if passing_indices else 0

    for i, fr in enumerate(finalist_results):
        fr["holm_adjusted_p_value"] = holm["adjusted_p_values"][i]
        fr["holm_rejected"] = holm["rejected"][i]
        fr["passed"] = finalist_passed[i]

    primary = finalist_results[primary_idx]
    winner_rank = finalist_ranks[primary_idx]
    return {
        "passed": bool(any(finalist_passed)),
        "selected_winner": {
            "index": winner_rank["index"],
            "label": winner_rank["label"],
            "before_mean": winner_rank["before_mean"],
            "after_mean": winner_rank["after_mean"],
            "selection_rel_change": winner_rank["rel_change"],
            "selection_rel_drop": winner_rank["rel_drop"],
        },
        "n_finalists": n_finalists,
        "holm": holm,
        "lockbox_gate": primary["gate"],
        "finalist_results": finalist_results,
        "selection_ranking": ranking,
    }
