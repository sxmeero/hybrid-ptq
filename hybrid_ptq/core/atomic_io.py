"""Crash-safe atomic file writers for JSON/text, bytes, safetensors, and PyTorch checkpoints."""

from __future__ import annotations

import os
import shutil
import stat
import sys
import tempfile
from pathlib import Path


def _fsync_path(path: str | Path) -> None:
    try:
        with open(path, "r+b") as f:
            f.flush()
            os.fsync(f.fileno())
    except OSError:
        # Some virtual/read-only filesystems reject r+b fsync; best-effort durability.
        pass


def atomic_write_text(path: str | Path, text: str, encoding: str = "utf-8") -> None:
    """Write ``text`` atomically via a same-directory temp file + ``fsync`` + ``os.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding=encoding) as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def atomic_write_bytes(path: str | Path, data: bytes | memoryview) -> None:
    """Write raw bytes atomically via a same-directory temp file + ``fsync`` + ``os.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def atomic_copy_file(src: str | Path, dst: str | Path, bufsize: int = 8 * 1024 * 1024) -> None:
    """Copy ``src`` to ``dst`` atomically via a same-directory temp file + ``fsync`` + ``os.replace``."""
    src_path = Path(src)
    target = Path(dst)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    try:
        with open(src_path, "rb") as fin, os.fdopen(fd, "wb") as fout:
            shutil.copyfileobj(fin, fout, length=bufsize)
            fout.flush()
            os.fsync(fout.fileno())
        os.replace(tmp_path, target)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def atomic_torch_save(obj, path: str | Path) -> None:
    """Save a PyTorch object atomically via a same-directory temp file + ``fsync`` + ``os.replace``."""
    import torch

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    try:
        with os.fdopen(fd, "wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def atomic_save_file(
    tensors: dict, path: str | Path, metadata: dict[str, str] | None = None
) -> None:
    """Save safetensors atomically via a same-directory temp file + ``fsync`` + ``os.replace``."""
    from safetensors.torch import save_file

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    os.close(fd)
    try:
        if metadata is not None:
            save_file(tensors, tmp_path, metadata=metadata)
        else:
            save_file(tensors, tmp_path)
        _fsync_path(tmp_path)
        os.replace(tmp_path, target)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def safe_rmtree(path: str | Path, ignore_errors: bool = False) -> None:
    """Remove a directory tree cleanly even if files carry read-only permissions (POSIX/NTFS)."""
    p = Path(path)
    if not p.exists():
        return

    def _clear_ro(func, target, _exc):
        try:
            os.chmod(target, stat.S_IWRITE | stat.S_IREAD)
            func(target)
        except OSError:
            if not ignore_errors:
                raise

    # Always pass ignore_errors=False to shutil.rmtree: CPython replaces onexc/onerror with a
    # no-op whenever ignore_errors=True is forwarded, which disables _clear_ro on read-only files.
    try:
        if sys.version_info >= (3, 12):
            shutil.rmtree(p, ignore_errors=False, onexc=_clear_ro)
        else:
            shutil.rmtree(p, ignore_errors=False, onerror=_clear_ro)
    except OSError:
        if not ignore_errors:
            raise
