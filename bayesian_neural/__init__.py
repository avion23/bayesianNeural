"""Exact, sampling-free Bayesian neural return forecasting."""

__version__ = "4.0.0"
from .checkpoint import BayesianPredictor, load_checkpoint_payload, save_checkpoint
from .config import RunConfig
from .data import MarketSeries, PreparedData, prepare_data, read_parquet
from .model import BayesianReturnModel
from .training import TrainingResult, train_model

__all__ = [
    "BayesianPredictor",
    "BayesianReturnModel",
    "MarketSeries",
    "PreparedData",
    "RunConfig",
    "TrainingResult",
    "load_checkpoint_payload",
    "prepare_data",
    "read_parquet",
    "save_checkpoint",
    "train_model",
    "__version__",
]
