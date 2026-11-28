"""Sampling-free analytical diagonal-PFP Bayesian neural network package.

Small, flat, libcurl-style public API:
  Data      : read_parquet, prepare_data, latest_window
  Model     : build_model, BayesianReturnModel, ModelOutput
  Train/Eval: train_model, predict_split, evaluate_predictions
  Pricer    : fair_value, prob_up, sigma_remaining
  Checkpoints & Calibration: save_checkpoint, BayesianPredictor, calibrate_intervals
"""

from __future__ import annotations

__version__ = "5.2.0"

from .calibration import (
    CalibratedIntervals,
    apply_dispersion_scale,
    calibrate_intervals,
    conformal_multipliers,
    fit_center_offset,
    fit_dispersion_scale,
)
from .checkpoint import BayesianPredictor, load_checkpoint_payload, save_checkpoint
from .config import RunConfig, override_config
from .data import (
    ExampleSplit,
    MarketSeries,
    Normalizer,
    PreparedData,
    latest_window,
    prepare_data,
    read_parquet,
)
from .evaluation import (
    EvaluationResult,
    PredictionArrays,
    evaluate_predictions,
    predictive_crps,
    predictive_nll,
)
from .fair_value import fair_value, prob_up, sigma_remaining
from .model import BayesianLinear, BayesianReturnModel, ModelOutput
from .probability import elbo_gaussian_crps, elbo_gaussian_nll, elbo_student_t_nll
from .progress import ProgressError, ProgressStore, build_run_identity
from .recipe import (
    RV6_HORIZONS,
    ResidualRecipeResult,
    fit_rv6_residualizer,
    make_residual_data,
    train_residual_recipe,
)
from .training import TrainingResult, build_model, predict_split, train_model

__all__ = [
    "BayesianLinear",
    "BayesianPredictor",
    "BayesianReturnModel",
    "CalibratedIntervals",
    "EvaluationResult",
    "ExampleSplit",
    "MarketSeries",
    "ModelOutput",
    "Normalizer",
    "PredictionArrays",
    "PreparedData",
    "ProgressError",
    "ProgressStore",
    "RV6_HORIZONS",
    "ResidualRecipeResult",
    "RunConfig",
    "TrainingResult",
    "__version__",
    "apply_dispersion_scale",
    "build_model",
    "build_run_identity",
    "calibrate_intervals",
    "conformal_multipliers",
    "elbo_gaussian_crps",
    "elbo_gaussian_nll",
    "elbo_student_t_nll",
    "evaluate_predictions",
    "fair_value",
    "fit_center_offset",
    "fit_dispersion_scale",
    "fit_rv6_residualizer",
    "latest_window",
    "load_checkpoint_payload",
    "make_residual_data",
    "override_config",
    "predict_split",
    "predictive_crps",
    "predictive_nll",
    "prepare_data",
    "prob_up",
    "read_parquet",
    "save_checkpoint",
    "sigma_remaining",
    "train_model",
    "train_residual_recipe",
]
