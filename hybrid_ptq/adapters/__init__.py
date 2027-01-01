from __future__ import annotations

import json
from pathlib import Path

from .base import FamilyAdapter, ModelSpec, TensorInfo, get_adapter, register_adapter


def load_prior(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


__all__ = [
    "FamilyAdapter",
    "ModelSpec",
    "TensorInfo",
    "get_adapter",
    "register_adapter",
    "load_prior",
]
