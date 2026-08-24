"""Public API for the canonical Bayesian return pipeline."""
from .bayesian_last_layer import BayesianReturnModel
from .canonical_bnn import VariationalLayer
from .inference import BNNInference
from .preprocessing import (
    BitcoinPreprocessor,
    NormalizationStats,
    PreprocessingResult,
    TargetNormalizationStats,
)
from .utils import beta_schedule, compute_loss, compute_metrics, sample_predictions

BNN = BayesianReturnModel

__all__ = [
    "BNN",
    "BayesianReturnModel",
    "VariationalLayer",
    "compute_loss",
    "beta_schedule",
    "sample_predictions",
    "compute_metrics",
    "BNNInference",
    "BitcoinPreprocessor",
    "NormalizationStats",
    "TargetNormalizationStats",
    "PreprocessingResult",
]
