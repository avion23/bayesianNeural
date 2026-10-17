"""Sampling-free analytical diagonal Gaussian return forecasting."""

__version__ = "5.0.0"
from .calibration import (
    CalibratedIntervals,
    apply_dispersion_scale,
    calibrate_intervals,
    conformal_multipliers,
    fit_dispersion_scale,
)
from .checkpoint import BayesianPredictor, load_checkpoint_payload, save_checkpoint
from .config import RunConfig
from .data import MarketSeries, PreparedData, prepare_data, read_parquet
from .model import BayesianReturnModel
from .progress import ProgressError, ProgressStore, build_run_identity
from .training import TrainingResult, train_model

__all__ = [
    "BayesianPredictor",
    "BayesianReturnModel",
    "CalibratedIntervals",
    "MarketSeries",
    "PreparedData",
    "RunConfig",
    "TrainingResult",
    "ProgressError",
    "ProgressStore",
    "apply_dispersion_scale",
    "build_run_identity",
    "calibrate_intervals",
    "conformal_multipliers",
    "fit_dispersion_scale",
    "load_checkpoint_payload",
    "prepare_data",
    "read_parquet",
    "save_checkpoint",
    "train_model",
    "__version__",
]
