"""Centralized numerical constants for numerical stability."""

from __future__ import annotations

from typing import Final

# Loose guard: division by zero where the denominator is expected to be O(1).
EPS_LOOSE: Final = 1e-8

# Tight guard: division by zero where the denominator can be very small.
EPS_TIGHT: Final = 1e-12

# Log guard: argument to log() that must stay positive.
EPS_LOG: Final = 1e-6

# Sigma clamp floor: minimum predicted volatility.
EPS_SIGMA: Final = 1e-6

# Domain ceiling for sigma-style metrics. Values above this are not realistic
# for this project and should not be treated as ordinary finite data just
# because the dtype can represent them.
SIGMA_CEIL: Final = 10.0

# Explicit variance-ratio bound shared by torch and numpy metrics (e.g. QLIKE).
RATIO_CEIL: Final = 1e12

# Probability clamp: floor/ceiling for CDF outputs before log().
EPS_PROB: Final = 1e-7

# EB_LAMBDA_MIN: floor on the EB-updated prior variance λ_l.
# A layer whose λ_l hits this floor is genuinely pruned/collapsed.
EB_LAMBDA_MIN: Final = 1e-8

# STD_FLOOR: minimum posterior std for VariationalLayer (shifted softplus).
STD_FLOOR: Final = 1e-4


def get_default_device() -> str:
    """Return best available device: mps > cuda > cpu."""
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"
