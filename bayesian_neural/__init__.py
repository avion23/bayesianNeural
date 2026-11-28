"""Sampling-free analytical diagonal Gaussian return forecasting."""

__version__ = "5.0.0"
from .calibration import (
    CalibratedIntervals,
    apply_dispersion_scale,
    calibrate_intervals,
    conformal_multipliers,
    fit_center_offset,
    fit_dispersion_scale,
)
from .checkpoint import BayesianPredictor, load_checkpoint_payload, save_checkpoint
from .config import RunConfig
from .data import MarketSeries, PreparedData, prepare_data, read_parquet
from .model import BayesianReturnModel
from .progress import ProgressError, ProgressStore, build_run_identity
from .recipe import (
    RV6_HORIZONS,
    ResidualRecipeResult,
    fit_rv6_residualizer,
    make_residual_data,
    train_residual_recipe,
)
from .training import TrainingResult, train_model

__all__ = [
    "BayesianPredictor",
    "BayesianReturnModel",
    "CalibratedIntervals",
    "MarketSeries",
    "PreparedData",
    "RunConfig",
    "RV6_HORIZONS",
    "ResidualRecipeResult",
    "TrainingResult",
    "ProgressError",
    "ProgressStore",
    "apply_dispersion_scale",
    "build_run_identity",
    "calibrate_intervals",
    "conformal_multipliers",
    "fit_center_offset",
    "fit_dispersion_scale",
    "fit_rv6_residualizer",
    "load_checkpoint_payload",
    "make_residual_data",
    "prepare_data",
    "read_parquet",
    "save_checkpoint",
    "train_model",
    "train_residual_recipe",
    "__version__",
]
