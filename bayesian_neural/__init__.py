"""Exact, sampling-free Bayesian neural return forecasting."""

__version__ = "4.0.0"
from .checkpoint import BayesianPredictor, load_checkpoint_payload, save_checkpoint
from .config import RunConfig
from .data import MarketSeries, PreparedData, prepare_data, read_parquet
from .model import BayesianReturnModel
from .progress import ProgressError, ProgressStore, build_run_identity
from .training import TrainingResult, train_model
from .tuning import tune_dynamic_hyperparameters, tune_dynamic_variance

__all__ = [
    "BayesianPredictor",
    "BayesianReturnModel",
    "MarketSeries",
    "PreparedData",
    "RunConfig",
    "TrainingResult",
    "ProgressError",
    "ProgressStore",
    "build_run_identity",
    "load_checkpoint_payload",
    "prepare_data",
    "read_parquet",
    "save_checkpoint",
    "train_model",
    "tune_dynamic_hyperparameters",
    "tune_dynamic_variance",
    "__version__",
]
