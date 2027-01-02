"""Pure runtime QA verification primitives (CPU-testable and GPU-ready)."""

from __future__ import annotations

import ast
import functools
import inspect
import math
import textwrap
from collections.abc import Callable
from typing import Any

LOCKED_PARITY_KEYS: tuple[str, ...] = ("seq_len", "chunk_size", "valid_vocab", "recurrent_dtype")

_RECURRENT_DTYPE_ALIASES: dict[str, str] = {
    "float": "float32",
    "float32": "float32",
    "fp32": "float32",
    "torch.float": "float32",
    "torch.float32": "float32",
    "float16": "float16",
    "fp16": "float16",
    "half": "float16",
    "torch.half": "float16",
    "torch.float16": "float16",
    "bfloat16": "bfloat16",
    "bf16": "bfloat16",
    "torch.bfloat16": "bfloat16",
}


def summarize_qa_result(
    checks: dict[str, bool],
    details: dict[str, Any] | None = None,
    *,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a QA report enforcing ``pass := bool(checks) and all(checks.values())``."""
    if not isinstance(checks, dict) or not checks:
        raise ValueError("checks must be a non-empty dict mapping check names to booleans")

    normalized: dict[str, bool] = {}
    for key, val in checks.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"check name must be a non-empty str, got {key!r}")
        if not isinstance(val, bool):
            raise ValueError(f"check {key!r} must have a bool value, got {val!r} ({type(val)})")
        normalized[key] = val

    failed_checks = [k for k, v in normalized.items() if not v]
    passed = len(failed_checks) == 0
    return {
        "pass": passed,
        "checks": normalized,
        "failed_checks": failed_checks,
        "details": dict(details) if details is not None else {},
        "meta": dict(meta) if meta is not None else {},
    }


def _validate_valid_vocab(valid_vocab: int | None, vocab_size: int) -> int | None:
    if valid_vocab is None:
        return None
    if isinstance(valid_vocab, bool) or not isinstance(valid_vocab, int):
        raise ValueError(f"valid_vocab must be an int or None, got {valid_vocab!r}")
    if valid_vocab <= 0 or valid_vocab > vocab_size:
        raise ValueError(
            f"valid_vocab must satisfy 0 < valid_vocab <= {vocab_size}, got {valid_vocab}"
        )
    return valid_vocab


def compute_finite_logit_diff(
    logits_a: Any,
    logits_b: Any,
    *,
    valid_vocab: int | None = None,
    raw_padded_vocab: bool = False,
) -> dict[str, Any]:
    """Compare two logit tensors over valid vocab while auditing padded tail leakage."""
    import torch
    import torch.nn.functional as F

    from ..core.kld_utils import mask_padded_vocab

    if tuple(logits_a.shape) != tuple(logits_b.shape):
        raise ValueError(
            f"logit shapes must match, got {tuple(logits_a.shape)} vs {tuple(logits_b.shape)}"
        )
    if logits_a.ndim == 0 or logits_a.numel() == 0:
        raise ValueError(
            f"logits must be non-empty with ndim >= 1, got shape {tuple(logits_a.shape)}"
        )

    vocab_size = int(logits_a.shape[-1])
    req_valid_vocab = _validate_valid_vocab(valid_vocab, vocab_size)
    v_eff = vocab_size if (raw_padded_vocab or req_valid_vocab is None) else req_valid_vocab
    tail_start = (
        req_valid_vocab if (req_valid_vocab is not None and req_valid_vocab < vocab_size) else None
    )
    padded_tail_tokens = vocab_size - tail_start if tail_start is not None else 0

    with torch.no_grad():
        a = logits_a.detach().float().reshape(-1, vocab_size)
        b = logits_b.detach().float().reshape(-1, vocab_size)
        valid_a = a[:, :v_eff]
        valid_b = b[:, :v_eff]

        non_finite_a = int((~torch.isfinite(valid_a)).sum().item())
        non_finite_b = int((~torch.isfinite(valid_b)).sum().item())
        all_finite = (non_finite_a == 0) and (non_finite_b == 0)

        padded_tail_max_abs_diff: float | None = None
        padded_tail_mean_abs_diff: float | None = None
        padded_tail_argmax_leaks = False
        if tail_start is not None:
            tail_a = a[:, tail_start:]
            tail_b = b[:, tail_start:]
            tail_finite_a = bool(torch.isfinite(tail_a).all().item())
            tail_finite_b = bool(torch.isfinite(tail_b).all().item())
            if tail_finite_a and tail_finite_b:
                tail_diff = (tail_a - tail_b).abs()
                padded_tail_max_abs_diff = float(tail_diff.max().item())
                padded_tail_mean_abs_diff = float(tail_diff.mean().item())
            if all_finite and tail_finite_a and tail_finite_b:
                leak_a = (a.argmax(dim=-1) >= tail_start).any().item()
                leak_b = (b.argmax(dim=-1) >= tail_start).any().item()
                padded_tail_argmax_leaks = bool(leak_a or leak_b)

        max_abs_diff: float | None = None
        mean_abs_diff: float | None = None
        logp_mae: float | None = None
        kl_a_to_b: float | None = None
        top1_agreement = 0.0

        if all_finite:
            diff = (valid_a - valid_b).abs()
            max_abs = float(diff.max().item())
            mean_abs = float(diff.mean().item())

            if (
                not raw_padded_vocab
                and req_valid_vocab is not None
                and req_valid_vocab < vocab_size
            ):
                masked_a = mask_padded_vocab(a, req_valid_vocab)
                masked_b = mask_padded_vocab(b, req_valid_vocab)
            else:
                masked_a = a
                masked_b = b

            logp_a = F.log_softmax(masked_a[:, :v_eff], dim=-1)
            logp_b = F.log_softmax(masked_b[:, :v_eff], dim=-1)
            lp_mae = float((logp_a - logp_b).abs().mean().item())
            probs_a = torch.exp(logp_a)
            kl_vec = (probs_a * (logp_a - logp_b)).sum(dim=-1)
            if bool(torch.isfinite(kl_vec).all().item()):
                kl_val = max(0.0, float(kl_vec.mean().item()))
            else:
                kl_val = float("nan")

            if all(math.isfinite(x) for x in (max_abs, mean_abs, lp_mae, kl_val)):
                max_abs_diff = max_abs
                mean_abs_diff = mean_abs
                logp_mae = lp_mae
                kl_a_to_b = kl_val
                top1_agreement = float(
                    (masked_a.argmax(dim=-1) == masked_b.argmax(dim=-1)).float().mean().item()
                )
            else:
                all_finite = False

    return {
        "all_finite": all_finite,
        "non_finite_a": non_finite_a,
        "non_finite_b": non_finite_b,
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "logp_mae": logp_mae,
        "top1_agreement": top1_agreement,
        "kl_a_to_b": kl_a_to_b,
        "valid_vocab": v_eff,
        "vocab_size": vocab_size,
        "raw_padded_vocab": bool(raw_padded_vocab),
        "padded_tail_tokens": padded_tail_tokens,
        "padded_tail_max_abs_diff": padded_tail_max_abs_diff,
        "padded_tail_mean_abs_diff": padded_tail_mean_abs_diff,
        "padded_tail_argmax_leaks": padded_tail_argmax_leaks,
    }


def verify_valid_vocab_masking(logits: Any, *, valid_vocab: int) -> dict[str, Any]:
    """Verify valid vocab is finite and ``mask_padded_vocab`` zeroes padded tail probability."""
    import torch
    import torch.nn.functional as F

    from ..core.kld_utils import mask_padded_vocab

    if logits.ndim == 0 or logits.numel() == 0:
        raise ValueError(
            f"logits must be non-empty with ndim >= 1, got shape {tuple(logits.shape)}"
        )
    vocab_size = int(logits.shape[-1])
    v_valid = _validate_valid_vocab(valid_vocab, vocab_size)
    if v_valid is None:
        raise ValueError("valid_vocab must be an int > 0")
    padded_tail_tokens = vocab_size - v_valid

    with torch.no_grad():
        flat = logits.detach().float().reshape(-1, vocab_size)
        non_finite_valid = int((~torch.isfinite(flat[:, :v_valid])).sum().item())
        masked = mask_padded_vocab(flat, v_valid)

        if padded_tail_tokens > 0:
            masked_tail_all_neginf = bool(torch.isneginf(masked[:, v_valid:]).all().item())
            if non_finite_valid == 0:
                probs = F.softmax(masked, dim=-1)
                padded_tail_prob: float | None = float(probs[:, v_valid:].sum(dim=-1).max().item())
                argmax_in_valid = bool((masked.argmax(dim=-1) < v_valid).all().item())
                raw_argmax_leaks: bool | None = (
                    bool((flat.argmax(dim=-1) >= v_valid).any().item())
                    if bool(torch.isfinite(flat).all().item())
                    else None
                )
            else:
                padded_tail_prob = None
                argmax_in_valid = False
                raw_argmax_leaks = None
        else:
            masked_tail_all_neginf = True
            padded_tail_prob = 0.0 if non_finite_valid == 0 else None
            argmax_in_valid = non_finite_valid == 0
            raw_argmax_leaks = False

    passed = (
        non_finite_valid == 0
        and masked_tail_all_neginf
        and padded_tail_prob is not None
        and padded_tail_prob <= 1e-12
        and argmax_in_valid
    )
    return {
        "passed": passed,
        "valid_vocab": v_valid,
        "vocab_size": vocab_size,
        "padded_tail_tokens": padded_tail_tokens,
        "non_finite_valid": non_finite_valid,
        "masked_tail_all_neginf": masked_tail_all_neginf,
        "padded_tail_prob": padded_tail_prob,
        "argmax_in_valid": argmax_in_valid,
        "raw_argmax_leaks": raw_argmax_leaks,
    }


def _iter_named_modules(root: Any):
    named_fn = getattr(root, "named_modules", None)
    if callable(named_fn):
        for name, mod in named_fn():
            yield (str(name) or type(mod).__name__, mod)
        return
    mods = getattr(root, "modules", None)
    if isinstance(mods, (list, tuple)):
        for idx, mod in enumerate(mods):
            yield (str(getattr(mod, "key", None) or f"module[{idx}]"), mod)
        return
    yield (type(root).__name__, root)


def _hook_display_name(fn: Any) -> str:
    return str(getattr(fn, "__qualname__", getattr(fn, "__name__", type(fn).__name__)))


def _has_non_none_return(body: list[ast.stmt]) -> bool:
    """Return True if statements directly in this function body can return a non-None value."""
    stack = list(body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Return):
            if node.value is not None and not (
                isinstance(node.value, ast.Constant) and node.value.value is None
            ):
                return True
            continue
        stack.extend(ast.iter_child_nodes(node))
    return False


def _static_hook_returns_non_none(fn: Any) -> bool | None:
    """Best-effort AST check whether a hook callable can return a non-None value.

    Returns ``True`` if a non-None return is found, ``False`` if only implicit/explicit
    ``None`` returns exist, or ``None`` if source inspection is unavailable.
    """
    target = fn
    while isinstance(target, functools.partial):
        target = target.func
    try:
        target = inspect.unwrap(target)
    except ValueError:
        return None
    if not inspect.isroutine(target) and callable(target):
        call_attr = type(target).__call__
        if inspect.isfunction(call_attr):
            target = call_attr

    code = getattr(target, "__code__", None)
    name = getattr(target, "__name__", "")
    if name == "<lambda>" and code is not None:
        src_file = inspect.getsourcefile(target)
        if src_file:
            try:
                with open(src_file, encoding="utf-8") as f:
                    file_tree = ast.parse(f.read(), src_file)
            except (OSError, SyntaxError, UnicodeDecodeError):
                return None
            for node in ast.walk(file_tree):
                if isinstance(node, ast.Lambda) and node.lineno == code.co_firstlineno:
                    return not (isinstance(node.body, ast.Constant) and node.body.value is None)
        return None

    try:
        src = textwrap.dedent(inspect.getsource(target))
        tree = ast.parse(src)
    except (OSError, TypeError, SyntaxError):
        return None

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return _has_non_none_return(node.body)
    return None


class HookReturnNoneGuard:
    """Context manager enforcing the ``exllamav3#723`` hook return-``None`` contract.

    ExLlamaV3's 4-stream hyper-connection residual passes ``hc_pending`` between modules;
    any forward hook returning a non-``None`` value silently replaces/corrupts it.
    """

    def __init__(self, module: Any) -> None:
        self.module = module
        self.hooks_inspected = 0
        self.hooks_invoked = 0
        self.violations: list[dict[str, Any]] = []
        self._saved: list[tuple[dict[Any, Any], Any, Any]] = []

    def __enter__(self) -> HookReturnNoneGuard:
        self.hooks_inspected = 0
        self.hooks_invoked = 0
        self.violations = []
        self._saved = []

        for mod_name, mod in _iter_named_modules(self.module):
            for attr_name in ("_forward_hooks", "_forward_pre_hooks"):
                hooks_dict = getattr(mod, attr_name, None)
                if not isinstance(hooks_dict, dict) or not hooks_dict:
                    continue
                for hook_id, orig_fn in list(hooks_dict.items()):
                    if not callable(orig_fn):
                        continue
                    self.hooks_inspected += 1
                    hook_name = _hook_display_name(orig_fn)

                    def _wrapped(
                        *args: Any,
                        _fn: Any = orig_fn,
                        _mod_name: str = mod_name,
                        _attr_name: str = attr_name,
                        _hook_id: Any = hook_id,
                        _hook_name: str = hook_name,
                        **kwargs: Any,
                    ) -> Any:
                        self.hooks_invoked += 1
                        ret = _fn(*args, **kwargs)
                        if ret is not None:
                            self.violations.append(
                                {
                                    "mode": "runtime",
                                    "module": _mod_name,
                                    "hook_type": _attr_name,
                                    "hook_id": str(_hook_id),
                                    "hook_name": _hook_name,
                                    "return_type": type(ret).__name__,
                                }
                            )
                        return ret

                    self._saved.append((hooks_dict, hook_id, orig_fn))
                    hooks_dict[hook_id] = _wrapped
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for hooks_dict, hook_id, orig_fn in reversed(self._saved):
            hooks_dict[hook_id] = orig_fn
        self._saved.clear()

    def report(self) -> dict[str, Any]:
        return {
            "passed": len(self.violations) == 0,
            "hooks_inspected": self.hooks_inspected,
            "hooks_invoked": self.hooks_invoked,
            "violations": list(self.violations),
        }


def check_hook_return_none_contract(
    module: Any,
    *,
    sample_run: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Audit registered forward/pre hooks for non-``None`` returns (``exllamav3#723``).

    When ``sample_run`` is provided, executes it inside ``HookReturnNoneGuard`` for exact
    runtime interception. When omitted, performs a non-destructive static AST audit of
    every registered hook callable.
    """
    if sample_run is not None:
        with HookReturnNoneGuard(module) as guard:
            sample_run()
        return guard.report()

    hooks_inspected = 0
    uninspectable: list[dict[str, str]] = []
    violations: list[dict[str, Any]] = []
    for mod_name, mod in _iter_named_modules(module):
        for attr_name in ("_forward_hooks", "_forward_pre_hooks"):
            hooks_dict = getattr(mod, attr_name, None)
            if not isinstance(hooks_dict, dict) or not hooks_dict:
                continue
            for hook_id, orig_fn in list(hooks_dict.items()):
                if not callable(orig_fn):
                    continue
                hooks_inspected += 1
                hook_name = _hook_display_name(orig_fn)
                verdict = _static_hook_returns_non_none(orig_fn)
                if verdict is True:
                    violations.append(
                        {
                            "mode": "static",
                            "module": mod_name,
                            "hook_type": attr_name,
                            "hook_id": str(hook_id),
                            "hook_name": hook_name,
                            "reason": "non-None return expression detected",
                        }
                    )
                elif verdict is None:
                    uninspectable.append(
                        {
                            "module": mod_name,
                            "hook_type": attr_name,
                            "hook_id": str(hook_id),
                            "hook_name": hook_name,
                        }
                    )
    return {
        "passed": len(violations) == 0,
        "hooks_inspected": hooks_inspected,
        "uninspectable_hooks": uninspectable,
        "violations": violations,
    }


def _normalize_recurrent_dtype(value: Any) -> str | None:
    if value is None:
        return None
    raw = str(value).strip().lower()
    return _RECURRENT_DTYPE_ALIASES.get(raw, raw)


def check_width_and_chunk_lock(cfg_a: dict[str, Any], cfg_b: dict[str, Any]) -> dict[str, Any]:
    """Verify identical width/chunk/vocab/recurrent-dtype settings (``exllamav3#724``)."""
    if not isinstance(cfg_a, dict) or not isinstance(cfg_b, dict):
        raise ValueError("cfg_a and cfg_b must both be dicts")

    mismatches: dict[str, dict[str, Any]] = {}
    for key in LOCKED_PARITY_KEYS:
        val_a = cfg_a.get(key)
        val_b = cfg_b.get(key)
        if key in ("seq_len", "chunk_size"):
            if val_a is None or val_b is None:
                mismatches[key] = {"a": val_a, "b": val_b, "reason": "missing_required_field"}
                continue
            if (
                isinstance(val_a, bool)
                or isinstance(val_b, bool)
                or not isinstance(val_a, int)
                or not isinstance(val_b, int)
            ):
                mismatches[key] = {"a": val_a, "b": val_b, "reason": "expected_int"}
                continue
            if val_a != val_b:
                mismatches[key] = {"a": val_a, "b": val_b, "reason": "value_mismatch"}
        elif key == "valid_vocab":
            if isinstance(val_a, bool) or isinstance(val_b, bool):
                mismatches[key] = {"a": val_a, "b": val_b, "reason": "expected_int_or_none"}
                continue
            if val_a != val_b:
                mismatches[key] = {"a": val_a, "b": val_b, "reason": "value_mismatch"}
        elif key == "recurrent_dtype":
            norm_a = _normalize_recurrent_dtype(val_a)
            norm_b = _normalize_recurrent_dtype(val_b)
            if norm_a is None or norm_b is None:
                mismatches[key] = {"a": val_a, "b": val_b, "reason": "missing_required_field"}
                continue
            if norm_a != norm_b:
                mismatches[key] = {"a": val_a, "b": val_b, "reason": "value_mismatch"}

    return {
        "passed": len(mismatches) == 0,
        "locked_keys": list(LOCKED_PARITY_KEYS),
        "mismatches": mismatches,
        "cfg_a": dict(cfg_a),
        "cfg_b": dict(cfg_b),
    }


def evaluate_disk_vs_ram_parity(
    logits_ram_1: Any,
    logits_ram_2: Any,
    logits_disk: Any,
    *,
    cfg_ram: dict[str, Any],
    cfg_disk: dict[str, Any],
    valid_vocab: int | None = None,
    max_excess_ratio: float = 4.0,
    abs_tol: float = 1e-3,
) -> dict[str, Any]:
    """Compare disk-streamed vs RAM-resident logits against the same-mode repeat baseline."""
    if max_excess_ratio < 1.0 or not math.isfinite(max_excess_ratio):
        raise ValueError(f"max_excess_ratio must be finite and >= 1.0, got {max_excess_ratio}")
    if abs_tol < 0.0 or not math.isfinite(abs_tol):
        raise ValueError(f"abs_tol must be finite and >= 0.0, got {abs_tol}")

    lock = check_width_and_chunk_lock(cfg_ram, cfg_disk)
    same_mode = compute_finite_logit_diff(logits_ram_1, logits_ram_2, valid_vocab=valid_vocab)
    disk_vs_ram = compute_finite_logit_diff(logits_ram_1, logits_disk, valid_vocab=valid_vocab)

    all_finite = bool(same_mode["all_finite"] and disk_vs_ram["all_finite"])
    threshold: float | None = None
    within_tolerance = False
    if all_finite:
        same_max = float(same_mode["max_abs_diff"])
        disk_max = float(disk_vs_ram["max_abs_diff"])
        threshold = max(float(abs_tol), float(max_excess_ratio) * same_max)
        within_tolerance = disk_max <= threshold

    passed = bool(lock["passed"] and all_finite and within_tolerance)
    return {
        "passed": passed,
        "all_finite": all_finite,
        "within_tolerance": within_tolerance,
        "threshold": threshold,
        "max_excess_ratio": float(max_excess_ratio),
        "abs_tol": float(abs_tol),
        "width_chunk_lock": lock,
        "same_mode": same_mode,
        "disk_vs_ram": disk_vs_ram,
    }


def evaluate_kv_drift_separation(
    logits_fp16: Any,
    logits_kv8: Any,
    logits_kv4: Any,
    *,
    valid_vocab: int | None = None,
    max_kv8_kl: float = 0.05,
    max_kv4_kl: float = 0.25,
) -> dict[str, Any]:
    """Verify bounded and properly ordered KV8/KV4 drift relative to FP16 KV cache."""
    if max_kv8_kl < 0.0 or not math.isfinite(max_kv8_kl):
        raise ValueError(f"max_kv8_kl must be finite and >= 0.0, got {max_kv8_kl}")
    if max_kv4_kl < 0.0 or not math.isfinite(max_kv4_kl):
        raise ValueError(f"max_kv4_kl must be finite and >= 0.0, got {max_kv4_kl}")

    kv8 = compute_finite_logit_diff(logits_fp16, logits_kv8, valid_vocab=valid_vocab)
    kv4 = compute_finite_logit_diff(logits_fp16, logits_kv4, valid_vocab=valid_vocab)
    all_finite = bool(kv8["all_finite"] and kv4["all_finite"])

    kv8_kl: float | None = None
    kv4_kl: float | None = None
    kv8_within_bound = False
    kv4_within_bound = False
    ordering_ok = False
    if all_finite:
        kv8_kl = float(kv8["kl_a_to_b"])
        kv4_kl = float(kv4["kl_a_to_b"])
        kv8_within_bound = kv8_kl <= float(max_kv8_kl)
        kv4_within_bound = kv4_kl <= float(max_kv4_kl)
        ordering_ok = kv8_kl <= kv4_kl + 1e-3

    passed = bool(all_finite and kv8_within_bound and kv4_within_bound and ordering_ok)
    return {
        "passed": passed,
        "all_finite": all_finite,
        "kv8_vs_fp16": kv8,
        "kv4_vs_fp16": kv4,
        "kv8_kl": kv8_kl,
        "kv4_kl": kv4_kl,
        "kv8_logp_mae": kv8["logp_mae"],
        "kv4_logp_mae": kv4["logp_mae"],
        "max_kv8_kl": float(max_kv8_kl),
        "max_kv4_kl": float(max_kv4_kl),
        "kv8_within_bound": kv8_within_bound,
        "kv4_within_bound": kv4_within_bound,
        "ordering_ok": ordering_ok,
    }


def evaluate_sustained_mtp_turns(
    turn_stats: list[dict[str, Any]],
    *,
    min_turns: int = 20,
    min_mean_acceptance: float = 0.05,
    max_nan_turns: int = 0,
) -> dict[str, Any]:
    """Evaluate sustained multi-turn MTP stability and acceptance (``#867``)."""
    if min_turns < 1:
        raise ValueError(f"min_turns must be >= 1, got {min_turns}")
    if max_nan_turns < 0:
        raise ValueError(f"max_nan_turns must be >= 0, got {max_nan_turns}")
    if not math.isfinite(min_mean_acceptance) or min_mean_acceptance < 0.0:
        raise ValueError(
            f"min_mean_acceptance must be finite and >= 0.0, got {min_mean_acceptance}"
        )

    nan_turns = 0
    finite_acceptances: list[float] = []
    finite_tok_s: list[float] = []
    per_turn_flags: list[tuple[bool, float]] = []

    for turn in turn_stats:
        has_nan_flag = bool(turn.get("has_nan", False)) or not bool(turn.get("all_finite", True))
        raw_acc = turn.get("acceptance")
        acc_val: float | None = None
        acc_bad = False
        if raw_acc is None or isinstance(raw_acc, bool):
            acc_bad = True
        else:
            try:
                cand = float(raw_acc)
            except (TypeError, ValueError):
                acc_bad = True
            else:
                if math.isfinite(cand):
                    acc_val = cand
                else:
                    acc_bad = True

        raw_tok_s = turn.get("tok_s")
        tok_s_bad = False
        if raw_tok_s is not None:
            if isinstance(raw_tok_s, bool):
                tok_s_bad = True
            else:
                try:
                    t_val = float(raw_tok_s)
                except (TypeError, ValueError):
                    tok_s_bad = True
                else:
                    if math.isfinite(t_val):
                        finite_tok_s.append(t_val)
                    else:
                        tok_s_bad = True

        turn_has_nan = has_nan_flag or acc_bad or tok_s_bad
        if turn_has_nan:
            nan_turns += 1
        if acc_val is not None and not turn_has_nan:
            finite_acceptances.append(acc_val)
        per_turn_flags.append((turn_has_nan, acc_val if acc_val is not None else 0.0))

    n_turns = len(turn_stats)
    enough_turns = n_turns >= int(min_turns)
    nan_ok = nan_turns <= int(max_nan_turns)
    mean_acceptance = (
        sum(finite_acceptances) / len(finite_acceptances) if finite_acceptances else 0.0
    )
    mean_tok_s = sum(finite_tok_s) / len(finite_tok_s) if finite_tok_s else None
    mean_acc_ok = bool(finite_acceptances) and mean_acceptance >= float(min_mean_acceptance)

    tail = per_turn_flags[-5:] if n_turns >= 5 else per_turn_flags
    final5_mean_acceptance = (sum(acc for _, acc in tail) / len(tail)) if tail else 0.0
    final5_nan_turns = sum(1 for is_nan, _ in tail if is_nan)
    final5_collapsed = bool(
        n_turns >= 5
        and (
            final5_mean_acceptance <= 0.0
            or (final5_nan_turns > 0 and final5_mean_acceptance < 0.5 * mean_acceptance)
        )
    )

    passed = bool(enough_turns and nan_ok and mean_acc_ok and not final5_collapsed)
    return {
        "passed": passed,
        "turns": n_turns,
        "min_turns": int(min_turns),
        "enough_turns": enough_turns,
        "nan_turns": nan_turns,
        "max_nan_turns": int(max_nan_turns),
        "nan_ok": nan_ok,
        "mean_acceptance": round(mean_acceptance, 6),
        "min_mean_acceptance": float(min_mean_acceptance),
        "mean_acc_ok": mean_acc_ok,
        "final5_mean_acceptance": round(final5_mean_acceptance, 6),
        "final5_nan_turns": final5_nan_turns,
        "final5_collapsed": final5_collapsed,
        "mean_tok_s": round(mean_tok_s, 3) if mean_tok_s is not None else None,
        "per_turn": list(turn_stats),
    }
