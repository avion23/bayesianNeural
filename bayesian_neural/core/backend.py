"""Runtime backend discovery and safe lazy resolution for analytical PFP."""

from __future__ import annotations

import os
import platform
import sys
from typing import Literal

BackendName = Literal["auto", "torch", "mlx", "native"]
ResolvedBackend = Literal["native", "mlx", "torch"]

_VALID_BACKENDS: tuple[str, ...] = ("auto", "torch", "mlx", "native")
_RESOLUTION_ORDER: tuple[ResolvedBackend, ...] = ("native", "mlx", "torch")


class BackendUnavailableError(RuntimeError):
    """Raised when an explicitly requested execution backend is unavailable."""


def _probe_torch() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except Exception:
        return False


def _probe_native() -> bool:
    if (
        sys.platform != "darwin"
        and os.environ.get("BAYESIAN_NEURAL_ENABLE_PORTABLE_C", "0") != "1"
    ):
        return False
    try:
        from .native_backend import is_native_available

        return bool(is_native_available())
    except Exception:
        return False


def _probe_mlx() -> bool:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return False
    try:
        import mlx.core as mx

        _ = mx.default_device()
        return True
    except Exception:
        return False


def is_backend_available(backend: ResolvedBackend) -> bool:
    """Lazily probe whether a concrete backend is usable on the current host."""
    if backend == "native":
        return _probe_native()
    if backend == "mlx":
        return _probe_mlx()
    if backend == "torch":
        return _probe_torch()
    raise ValueError(f"Unknown backend: {backend!r}")


def available_backends() -> tuple[ResolvedBackend, ...]:
    """Return available backends in preference order via lazy runtime probing."""
    return tuple(name for name in _RESOLUTION_ORDER if is_backend_available(name))


def resolve_backend(backend: BackendName | str = "auto") -> ResolvedBackend:
    """Resolve `"auto"` or an explicit backend name with safe CI fallback to `"torch"`."""
    if not isinstance(backend, str) or backend not in _VALID_BACKENDS:
        raise ValueError(
            f"Unsupported backend {backend!r}; expected one of {_VALID_BACKENDS}"
        )
    if backend == "auto":
        for candidate in _RESOLUTION_ORDER:
            if is_backend_available(candidate):
                return candidate
        return "torch"

    resolved: ResolvedBackend = backend  # type: ignore[assignment]
    if is_backend_available(resolved):
        return resolved
    raise BackendUnavailableError(
        f"Requested backend {backend!r} is not available on this host "
        f"(available: {available_backends()})"
    )


__all__ = [
    "BackendName",
    "BackendUnavailableError",
    "ResolvedBackend",
    "available_backends",
    "is_backend_available",
    "resolve_backend",
]
