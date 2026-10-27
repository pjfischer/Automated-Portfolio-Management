"""Array backend selection: CuPy on the GB10 when available, NumPy otherwise.

Every numeric module imports ``xp`` from here and writes array code once. Set
``SPM_FORCE_CPU=1`` to run the whole pipeline on NumPy (used by the parity tests).
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from typing import Any

import numpy as np

_FORCE_CPU = os.environ.get("SPM_FORCE_CPU", "0") == "1"

try:  # pragma: no cover - depends on hardware
    if _FORCE_CPU:
        raise ImportError("forced CPU")
    import cupy as _cp

    _cp.cuda.runtime.getDeviceCount()
    xp = _cp
    GPU = True
except Exception:  # noqa: BLE001
    _cp = None
    xp = np
    GPU = False


def to_device(a: Any, dtype=np.float64):
    """Move a NumPy array / DataFrame values onto the active backend."""
    arr = np.ascontiguousarray(np.asarray(a, dtype=dtype))
    return xp.asarray(arr) if GPU else arr


def to_host(a: Any) -> np.ndarray:
    """Return a NumPy array regardless of backend."""
    if GPU and isinstance(a, _cp.ndarray):
        return _cp.asnumpy(a)
    return np.asarray(a)


def device_name() -> str:
    if not GPU:
        return "cpu (numpy)"
    try:
        props = _cp.cuda.runtime.getDeviceProperties(0)
        return props["name"].decode() if isinstance(props["name"], bytes) else str(props["name"])
    except Exception:  # noqa: BLE001
        return "cuda"


def torch_device():
    """Return the torch device to use for the optimizer (lazy torch import)."""
    import torch

    if not _FORCE_CPU and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def sync() -> None:
    if GPU:
        _cp.cuda.Stream.null.synchronize()


@contextmanager
def timer(label: str, log: dict | None = None):
    """Time a block (synchronising the GPU) and optionally record into ``log``."""
    sync()
    t0 = time.perf_counter()
    yield
    sync()
    dt = time.perf_counter() - t0
    if log is not None:
        log[label] = dt
