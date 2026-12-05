"""Crash-safe checkpoint writing.

``torch.save(obj, path)`` truncates ``path`` first and then streams the tensors: if the process / the machine dies
during the write, ``path`` stays behind as a 0-byte (or half-written) file that can no longer be loaded nor resumed
from. :func:`atomic_torch_save` writes a sibling ``<path>.tmp``, flushes it to disk and only then renames it over
``path``, so an interrupted save leaves the previous checkpoint intact.
"""

from __future__ import annotations

import os
from typing import Any

import torch


def _fsync_dir(directory: str) -> None:
    """Make the rename durable (best effort: some file systems do not allow fsync on a directory)."""
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def atomic_torch_save(obj: Any, path: str | os.PathLike) -> None:
    """``torch.save`` that never leaves a truncated checkpoint behind.

    The object is serialized to ``<path>.tmp``, written through to the storage and atomically renamed onto ``path``.
    A crash / power loss during the save therefore keeps the previous ``path`` (or leaves no file at all on the very
    first save) instead of an unloadable 0-byte checkpoint. The temporary file is removed if the save raises.
    """
    path = os.fspath(path)
    tmp = f"{path}.tmp"
    try:
        with open(tmp, "wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        if os.path.getsize(tmp) == 0:
            raise RuntimeError(f"serialized checkpoint {tmp} is empty")
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    _fsync_dir(os.path.dirname(os.path.abspath(path)))
