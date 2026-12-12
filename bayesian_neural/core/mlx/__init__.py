"""Apple Silicon MLX backend package for the analytical Stein-Weierstrass BNN."""

from __future__ import annotations

from .kernels import (
    LOG_VARIANCE_MAX,
    LOG_VARIANCE_MIN,
    LOG_VARIANCE_RANGE,
    elbo_gaussian_nll,
    is_mlx_available,
    predictive_gaussian_nll,
    predictive_nll_crps_hybrid,
)
from .model import (
    MlxBNN,
    MlxModelConfig,
    MlxModelOutput,
    MlxPrecomputedInputs,
)
from .train import MlxTrainingResult, train_mlx

__all__ = [
    "LOG_VARIANCE_MAX",
    "LOG_VARIANCE_MIN",
    "LOG_VARIANCE_RANGE",
    "MlxBNN",
    "MlxModelConfig",
    "MlxModelOutput",
    "MlxPrecomputedInputs",
    "MlxTrainingResult",
    "elbo_gaussian_nll",
    "is_mlx_available",
    "predictive_gaussian_nll",
    "predictive_nll_crps_hybrid",
    "train_mlx",
]
