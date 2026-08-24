"""Canonical Bayesian return model."""
from .bayesian_last_layer import (
    BayesianReturnModel,
    FullCovarianceGaussianHead,
)

BNN = BayesianReturnModel

__all__ = [
    "BNN",
    "BayesianReturnModel",
    "FullCovarianceGaussianHead",
]
