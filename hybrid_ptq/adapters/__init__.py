from __future__ import annotations

import json
from pathlib import Path

from .base import FamilyAdapter, ModelSpec, TensorInfo, get_adapter, register_adapter


def load_prior(path: str | Path) -> dict:
    from ..core.vram_compiler import validate_prior

    prior = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate_prior(prior)


__all__ = [
    "FamilyAdapter",
    "ModelSpec",
    "TensorInfo",
    "get_adapter",
    "register_adapter",
    "load_prior",
]
