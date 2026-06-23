"""Centralized numerical constants for numerical stability."""

from __future__ import annotations

from typing import Final

# Loose guard: division by zero where the denominator is expected to be O(1).
EPS_LOOSE: Final = 1e-8

# Tight guard: division by zero where the denominator can be very small.
EPS_TIGHT: Final = 1e-12

# Log guard: argument to log() that must stay positive.
EPS_LOG: Final = 1e-6

# Probability clamp: floor/ceiling for CDF outputs before log().
EPS_PROB: Final = 1e-7


def get_default_device() -> str:
    """Return best available device: mps > cuda > cpu."""
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"
