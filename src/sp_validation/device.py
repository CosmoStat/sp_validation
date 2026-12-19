"""Adaptive CPU/GPU execution helpers for JAX-backed ``sp_validation`` workloads.

Provides one canonical backend selector (``device="auto" | "cpu" | "gpu"``)
honoring ``SPV_DEVICE`` and detecting live JAX accelerators, plus measured
default batch chunk sizes for CLOE-JAX likelihood evaluation on Alliance
clusters (H100/A100 GPUs vs multi-core CPUs).
"""

from __future__ import annotations

import os

_VALID_DEVICES = frozenset({"auto", "cpu", "gpu"})


def has_jax_gpu() -> bool:
    """Return True when JAX has at least one live GPU device."""
    try:
        import jax

        return any(d.platform == "gpu" for d in jax.devices())
    except Exception:
        return False


def resolve_device(device: str | None = None) -> str:
    """Resolve ``"auto"``, ``"cpu"``, or ``"gpu"`` to ``"cpu"`` or ``"gpu"``.

    Falls back to ``SPV_DEVICE`` (default ``"auto"``) when ``device`` is None.
    Raises ``RuntimeError`` if ``"gpu"`` is explicitly requested with no GPU
    visible to JAX.
    """
    choice = (device or os.environ.get("SPV_DEVICE") or "auto").strip().lower()
    if choice not in _VALID_DEVICES:
        raise ValueError(
            f"unknown device {choice!r}; choose from {sorted(_VALID_DEVICES)}"
        )
    if choice == "cpu":
        return "cpu"
    gpu_ok = has_jax_gpu()
    if choice == "gpu":
        if not gpu_ok:
            raise RuntimeError("device='gpu' requested but JAX reports no GPU devices")
        return "gpu"
    return "gpu" if gpu_ok else "cpu"


def recommended_cloe_chunk(
    device: str | None = None, *, nonlinear: bool = False
) -> int:
    """Measured throughput-optimal ``vmap`` chunk size for CLOE-JAX batches.

    On GPU (H100/A100), large contiguous batches saturate FP64 SMs while
    staying well within 40–80 GB HBM (including 10–40 GB MIG slices).
    On CPU, moderate chunks capture AVX-512 SIMD / BLAS efficiency without
    inflating per-worker RSS across multi-process sampler pools.
    """
    resolved = resolve_device(device)
    if resolved == "gpu":
        return 256 if nonlinear else 512
    return 32 if nonlinear else 64


def configure_jax_runtime(device: str | None = None, *, threads: int = 1) -> str:
    """Configure environment and JAX flags for CPU or GPU before backend init.

    Sets ``XLA_PYTHON_CLIENT_PREALLOCATE``, ``JAX_DEFAULT_MATMUL_PRECISION``,
    ``XLA_FLAGS``, ``OMP_NUM_THREADS``, and (for ``device="cpu"``)
    ``JAX_PLATFORMS`` before probing ``jax.devices()`` so XLA initializes with
    the requested memory, precision, and thread configuration. Returns the
    resolved backend (``"cpu"`` or ``"gpu"``).
    """
    choice = (device or os.environ.get("SPV_DEVICE") or "auto").strip().lower()
    if choice not in _VALID_DEVICES:
        raise ValueError(
            f"unknown device {choice!r}; choose from {sorted(_VALID_DEVICES)}"
        )

    t = max(1, int(threads))
    # Set allocator, precision, and CPU thread flags prior to any jax.devices()
    # call that initializes the XLA backend. CPU-specific XLA_FLAGS are ignored
    # on GPU; XLA_PYTHON_CLIENT_PREALLOCATE is ignored on CPU.
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")
    os.environ["XLA_FLAGS"] = (
        f"--xla_cpu_multi_thread_eigen={str(t > 1).lower()} "
        f"intra_op_parallelism_threads={t}"
    )
    os.environ["OMP_NUM_THREADS"] = str(t)

    import sys

    jax_mod = sys.modules.get("jax")
    if jax_mod is not None:
        jax_mod.config.update("jax_default_matmul_precision", "highest")

    if choice == "cpu":
        os.environ.setdefault("JAX_PLATFORMS", "cpu")
        if jax_mod is not None:
            jax_mod.config.update("jax_platforms", "cpu")
        return "cpu"

    return resolve_device(choice)
