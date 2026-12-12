"""Compatibility facade re-exporting the Apple Silicon MLX backend from ``core.mlx``."""

from __future__ import annotations

from .mlx import (
    LOG_VARIANCE_MAX,
    LOG_VARIANCE_MIN,
    LOG_VARIANCE_RANGE,
    MlxBNN,
    MlxModelConfig,
    MlxModelOutput,
    MlxPrecomputedInputs,
    MlxTrainingResult,
    elbo_gaussian_nll,
    is_mlx_available,
    predictive_gaussian_nll,
    predictive_nll_crps_hybrid,
    train_mlx,
)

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
