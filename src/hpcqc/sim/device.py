"""Device choice for the statevector engine: cpu | gpu | auto.

The engine functions (sim/numpy_sv.py) move the start state to the chosen device; every Generator and FixedGate
dispatches on the array type (numpy -> CPU code, CuPy -> sim/gpu.py kernels), so one code path serves both.
Inputs and outputs of the engine functions are always numpy arrays / floats.

auto: the GPU is used when CuPy and a CUDA device are available and the vector length d is at least `min_dim`
(default 2^15). Measured on an RTX 4070 Laptop (adjoint energy+gradient, 40 Pauli rotations + weighted ZZ cost,
single-thread BLAS): GPU/CPU speed 0.2x at n=12, 0.7x at 14, 2.1x at 15, 5.4x at 16, 11x at 17, 16x at 18, 21-23x at
20-22. Below 2^15 kernel launch overhead dominates. Override with HPCQC_DEVICE=cpu|gpu|auto and HPCQC_GPU_MIN_DIM.
The exact DLA never uses this module (it runs over GF(p) on the CPU).
"""

from __future__ import annotations

import os

import numpy as np

_MODE = os.environ.get("HPCQC_DEVICE", "auto")
_MIN_DIM = int(os.environ.get("HPCQC_GPU_MIN_DIM", str(1 << 15)))
_CP = None  # cupy module once imported; False if unavailable


def cupy():
    """The cupy module, or None if it cannot be used (not installed, no device)."""
    global _CP
    if _CP is None:
        try:
            import cupy as cp

            cp.cuda.runtime.getDeviceCount()
            _CP = cp
        except Exception:
            _CP = False
    return _CP or None


def configure(mode: str | None = None, min_dim: int | None = None):
    global _MODE, _MIN_DIM
    if mode is not None:
        if mode not in ("cpu", "gpu", "auto"):
            raise ValueError(f"device must be cpu, gpu or auto, not {mode!r}")
        if mode == "gpu" and cupy() is None:
            raise RuntimeError("device: gpu requested but CuPy/CUDA is not available (uv pip install cupy-cuda12x)")
        _MODE = mode
    if min_dim is not None:
        _MIN_DIM = int(min_dim)


def mode() -> str:
    return _MODE


def use_gpu(d: int) -> bool:
    if _MODE == "cpu":
        return False
    if _MODE == "gpu":
        return cupy() is not None
    return d >= _MIN_DIM and cupy() is not None


def describe(d: int) -> str:
    return "gpu" if use_gpu(d) else "cpu"


def on_gpu(a) -> bool:
    return type(a) is not np.ndarray and _CP and isinstance(a, _CP.ndarray)


def xp_of(a):
    return _CP if on_gpu(a) else np


_LAST = [None, None]  # one-entry cache: (host array, device copy) for the constant start state


_SIMULATE_FULL = os.environ.get("HPCQC_SIMULATE_GPU_FULL") == "1"  # test hook: behave as if the GPU were full


def put(psi):
    """Host -> device if the GPU is selected for this size; returns complex128."""
    if on_gpu(psi):
        return psi
    if _SIMULATE_FULL and not FALLBACKS:
        _gpu_full(RuntimeError("simulated by HPCQC_SIMULATE_GPU_FULL"))
    psi = np.asarray(psi, dtype=complex)
    if not use_gpu(psi.shape[-1]):
        return psi
    if _LAST[0] is psi:
        return _LAST[1]
    try:
        dev = _CP.asarray(psi)
    except Exception as e:  # cupy OutOfMemoryError / CUDA context errors
        if _MODE != "auto":
            raise
        _gpu_full(e)
        return psi
    _LAST[0], _LAST[1] = psi, dev
    return dev


def once(psi):
    """A host vector on the GPU for one computation (not kept, unlike put), or None where the CPU is used."""
    if not use_gpu(psi.shape[-1]):
        return None
    try:
        return _CP.asarray(np.asarray(psi, dtype=complex))
    except Exception as e:  # cupy OutOfMemoryError / CUDA context errors
        if _MODE != "auto":
            raise
        _gpu_full(e)
        return None


FALLBACKS = []  # (reason) per process; the runner copies it into the run JSON


def _gpu_full(e):
    """auto mode: the GPU cannot take this state (another process holds the memory). Run on the CPU from here on
    in this process (same float64 arithmetic) instead of failing the run; recorded once in FALLBACKS."""
    global _MODE
    import sys

    _MODE = "cpu"
    _LAST[0] = _LAST[1] = None
    msg = f"GPU unusable ({type(e).__name__}: {str(e)[:100]}); device auto fell back to the CPU"
    FALLBACKS.append(msg)
    print(f"[hpcqc.device] {msg}", file=sys.stderr, flush=True)
    try:
        if _CP:
            _CP.get_default_memory_pool().free_all_blocks()
    except Exception:
        pass


def host(a):
    return _CP.asnumpy(a) if on_gpu(a) else a
