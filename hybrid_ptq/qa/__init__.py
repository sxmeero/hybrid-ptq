"""Runtime verification package (``hybrid-ptq qa``) for stock EXL3 checkpoints."""

from __future__ import annotations

from .checks import (
    HookReturnNoneGuard,
    check_hook_return_none_contract,
    check_width_and_chunk_lock,
    compute_finite_logit_diff,
    evaluate_disk_vs_ram_parity,
    evaluate_kv_drift_separation,
    evaluate_sustained_mtp_turns,
    summarize_qa_result,
    verify_valid_vocab_masking,
)
from .profiler import FourStageProfiler, StageSnapshot, query_nvidia_smi, read_proc_mem_mib
from .runner import main, run_qa_suite

__all__ = [
    "FourStageProfiler",
    "HookReturnNoneGuard",
    "StageSnapshot",
    "check_hook_return_none_contract",
    "check_width_and_chunk_lock",
    "compute_finite_logit_diff",
    "evaluate_disk_vs_ram_parity",
    "evaluate_kv_drift_separation",
    "evaluate_sustained_mtp_turns",
    "main",
    "query_nvidia_smi",
    "read_proc_mem_mib",
    "run_qa_suite",
    "summarize_qa_result",
    "verify_valid_vocab_masking",
]
