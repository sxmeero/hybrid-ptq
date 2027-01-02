"""4-stage GPU (``nvidia-smi`` + torch CUDA) and host RAM (``VmRSS`` / ``VmHWM``) profiler."""

from __future__ import annotations

import math
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

CANONICAL_STAGES: tuple[str, ...] = ("idle", "loaded", "prefill", "decode")

_UNIT_TO_MIB: dict[str, float] = {
    "b": 1.0 / (1024.0 * 1024.0),
    "kb": 1.0 / 1024.0,
    "mb": 1.0,
    "gb": 1024.0,
}


@dataclass(frozen=True)
class StageSnapshot:
    """Memory snapshot captured at a single lifecycle stage."""

    stage: str
    timestamp_s: float
    gpu_used_mib: float | None
    gpu_total_mib: float | None
    torch_alloc_mib: float | None
    torch_reserved_mib: float | None
    torch_max_alloc_mib: float | None
    host_rss_mib: float | None
    host_vmhwm_mib: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def query_nvidia_smi(device_index: int = 0) -> tuple[float | None, float | None]:
    """Query ``nvidia-smi`` for ``(memory.used, memory.total)`` in MiB.

    Returns ``(None, None)`` gracefully when ``nvidia-smi`` is unavailable or fails.
    """
    if isinstance(device_index, bool) or not isinstance(device_index, int):
        raise ValueError(f"device_index must be a non-negative int, got {device_index!r}")
    if device_index < 0:
        raise ValueError(f"device_index must be >= 0, got {device_index}")

    exe = shutil.which("nvidia-smi")
    if not exe:
        return (None, None)

    cmd = [
        exe,
        "--query-gpu=memory.used,memory.total",
        "--format=csv,noheader,nounits",
        "-i",
        str(device_index),
    ]
    try:
        proc = subprocess.run(  # noqa: S603
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
            shell=False,
        )
    except (OSError, subprocess.SubprocessError):
        return (None, None)

    if proc.returncode != 0 or not proc.stdout:
        return (None, None)

    first_line = next((ln.strip() for ln in proc.stdout.splitlines() if ln.strip()), "")
    parts = [p.strip() for p in first_line.split(",")]
    if len(parts) < 2:
        return (None, None)

    try:
        used = float(parts[0])
        total = float(parts[1])
    except ValueError:
        return (None, None)

    if not (math.isfinite(used) and math.isfinite(total)):
        return (None, None)
    return (used, total)


def _parse_proc_mem_line_mib(line: str) -> float | None:
    parts = line.split(":", 1)
    if len(parts) != 2:
        return None
    fields = parts[1].strip().split()
    if not fields:
        return None
    try:
        value = float(fields[0])
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    unit = fields[1].lower() if len(fields) >= 2 else "kb"
    scale = _UNIT_TO_MIB.get(unit)
    if scale is None:
        return None
    return value * scale


def read_proc_mem_mib(
    proc_status_path: str | Path = "/proc/self/status",
) -> tuple[float | None, float | None]:
    """Read ``(VmRSS, VmHWM)`` in MiB from Linux ``/proc/self/status``.

    Returns ``(None, None)`` gracefully on Windows or when the file cannot be read.
    """
    path = Path(proc_status_path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return (None, None)

    rss_mib: float | None = None
    vmhwm_mib: float | None = None
    for line in text.splitlines():
        if line.startswith("VmRSS:"):
            rss_mib = _parse_proc_mem_line_mib(line)
        elif line.startswith("VmHWM:"):
            vmhwm_mib = _parse_proc_mem_line_mib(line)
    return (rss_mib, vmhwm_mib)


def _query_torch_mem_mib(device_index: int = 0) -> tuple[float | None, float | None, float | None]:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return (None, None, None)
    try:
        if not torch_mod.cuda.is_available():
            return (None, None, None)
        if device_index >= int(torch_mod.cuda.device_count()):
            return (None, None, None)
        scale = 1024.0 * 1024.0
        alloc = float(torch_mod.cuda.memory_allocated(device_index)) / scale
        reserved = float(torch_mod.cuda.memory_reserved(device_index)) / scale
        max_alloc = float(torch_mod.cuda.max_memory_allocated(device_index)) / scale
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return (None, None, None)
    return (alloc, reserved, max_alloc)


def _max_or_none(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None and math.isfinite(v)]
    return max(present) if present else None


class FourStageProfiler:
    """Record memory snapshots across ``idle``, ``loaded``, ``prefill``, and ``decode``."""

    def __init__(
        self,
        device_index: int = 0,
        proc_status_path: str | Path = "/proc/self/status",
    ) -> None:
        if isinstance(device_index, bool) or not isinstance(device_index, int):
            raise ValueError(f"device_index must be a non-negative int, got {device_index!r}")
        if device_index < 0:
            raise ValueError(f"device_index must be >= 0, got {device_index}")
        self.device_index = device_index
        self.proc_status_path = Path(proc_status_path)
        self.snapshots: list[StageSnapshot] = []

    def record(self, stage: str) -> StageSnapshot:
        """Capture and append a memory snapshot for ``stage``."""
        if not isinstance(stage, str) or not stage.strip():
            raise ValueError(f"stage must be a non-empty string, got {stage!r}")
        stage_name = stage.strip()
        gpu_used, gpu_total = query_nvidia_smi(self.device_index)
        torch_alloc, torch_reserved, torch_max_alloc = _query_torch_mem_mib(self.device_index)
        host_rss, host_vmhwm = read_proc_mem_mib(self.proc_status_path)
        snap = StageSnapshot(
            stage=stage_name,
            timestamp_s=time.time(),
            gpu_used_mib=gpu_used,
            gpu_total_mib=gpu_total,
            torch_alloc_mib=torch_alloc,
            torch_reserved_mib=torch_reserved,
            torch_max_alloc_mib=torch_max_alloc,
            host_rss_mib=host_rss,
            host_vmhwm_mib=host_vmhwm,
        )
        self.snapshots.append(snap)
        return snap

    def summary(self) -> dict[str, Any]:
        """Compute peak MiB/GiB metrics and canonical stage completeness."""
        recorded_order = [s.stage for s in self.snapshots]
        recorded_set = set(recorded_order)
        missing_stages = [s for s in CANONICAL_STAGES if s not in recorded_set]
        stages_complete = len(missing_stages) == 0

        peak_gpu_used_mib = _max_or_none([s.gpu_used_mib for s in self.snapshots])
        peak_gpu_total_mib = _max_or_none([s.gpu_total_mib for s in self.snapshots])
        peak_torch_alloc_mib = _max_or_none([s.torch_alloc_mib for s in self.snapshots])
        peak_torch_reserved_mib = _max_or_none([s.torch_reserved_mib for s in self.snapshots])
        peak_torch_max_alloc_mib = _max_or_none([s.torch_max_alloc_mib for s in self.snapshots])
        peak_host_rss_mib = _max_or_none([s.host_rss_mib for s in self.snapshots])
        peak_host_vmhwm_mib = _max_or_none([s.host_vmhwm_mib for s in self.snapshots])

        stages: dict[str, dict[str, Any]] = {}
        for snap in self.snapshots:
            stages[snap.stage] = snap.to_dict()

        return {
            "device_index": self.device_index,
            "canonical_stages": list(CANONICAL_STAGES),
            "recorded_stages": recorded_order,
            "missing_stages": missing_stages,
            "stages_complete": stages_complete,
            "peak_gpu_used_mib": peak_gpu_used_mib,
            "peak_gpu_used_gib": (
                round(peak_gpu_used_mib / 1024.0, 4) if peak_gpu_used_mib is not None else None
            ),
            "peak_gpu_total_mib": peak_gpu_total_mib,
            "peak_torch_alloc_mib": peak_torch_alloc_mib,
            "peak_torch_reserved_mib": peak_torch_reserved_mib,
            "peak_torch_max_alloc_mib": peak_torch_max_alloc_mib,
            "peak_torch_max_alloc_gib": (
                round(peak_torch_max_alloc_mib / 1024.0, 4)
                if peak_torch_max_alloc_mib is not None
                else None
            ),
            "peak_host_rss_mib": peak_host_rss_mib,
            "peak_host_vmhwm_mib": peak_host_vmhwm_mib,
            "peak_host_vmhwm_gib": (
                round(peak_host_vmhwm_mib / 1024.0, 4) if peak_host_vmhwm_mib is not None else None
            ),
            "stages": stages,
            "snapshots": [s.to_dict() for s in self.snapshots],
        }
