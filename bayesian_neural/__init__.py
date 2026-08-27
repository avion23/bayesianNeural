"""Canonical public API for the sampling-free Bayesian return model."""
from .baseline import UnconditionalStudentT, fit_unconditional_student_t
from .checkpoint import (
    CHECKPOINT_SCHEMA,
    LoadedCheckpoint,
    Prediction,
    load_checkpoint,
    save_checkpoint,
)
from .config import RunConfig
from .data import FEATURE_NAMES, MarketSeries, Normalizer, PreparedData, prepare_data
from .model import BayesianReturnModel, FullCovarianceGaussianHead, ModelOutput
from .training import TrainingResult, train_model

__all__ = [
    "CHECKPOINT_SCHEMA",
    "FEATURE_NAMES",
    "BayesianReturnModel",
    "FullCovarianceGaussianHead",
    "LoadedCheckpoint",
    "MarketSeries",
    "ModelOutput",
    "Normalizer",
    "Prediction",
    "PreparedData",
    "RunConfig",
    "TrainingResult",
    "UnconditionalStudentT",
    "fit_unconditional_student_t",
    "load_checkpoint",
    "prepare_data",
    "save_checkpoint",
    "train_model",
]
