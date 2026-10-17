"""The phase-15 ``residual_rv6`` recipe and its phase-18 calibration layer.

Composes RV6 OLS, f10 inputs and the production training/calibration kernels.
The point incumbent remains RV6 OLS (``docs/leaderboard.md``); the calibrated
residual BNN replaces raw_f10 for uncertainty in its phase-18 row, not points.
``scripts/verify_recipe.py`` certifies its uncalibrated test arrays bitwise
against all twelve ``results/phase15/predictions/residual_rv6__*.npz`` cells.
Use the phase-15 clipfix config (lr=.01, clip=150, KL=.1, no warmup,
100 epochs, patience=40, min_epochs=10, one thread) for that certificate.

Checkpoint selection is RESIDUAL-space validation NLL, exactly as in phases
8/15/17. Phase 8's mapped-back validation NLL selects *arms*, not epochs.
Calibration is validation-only and empirical: checkpoint selection reuses
those labels, and temporal exchangeability is not guaranteed.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch

from .baseline import RvOls, fit_rv_ols, multi_scale_log_rv_features
from .calibration import CalibratedIntervals, calibrate_intervals
from .config import RunConfig
from .data import MarketSeries, Normalizer, PreparedData, prepare_data
from .evaluation import PredictionArrays
from .model import BayesianReturnModel
from .training import TrainingResult, _normalized_tensors, predict_split, train_model

RV6_HORIZONS = (61, 183, 549, 1647, 2745, 12078)
_F10_HORIZONS = (61, 549, 2745, 12078)


@dataclass(frozen=True)
class ResidualRecipeResult:
    """Fitted recipe; ``data`` has original targets and augmented f10 inputs.

    ``train_result`` retains residual-space metrics/data unchanged. Call
    :meth:`predict` for original-normalized-target predictions. Calibration
    applies to test predictions in those same units, never training metrics.
    """

    model: BayesianReturnModel
    config: RunConfig
    data: PreparedData
    rv_ols: RvOls
    train_result: TrainingResult
    calibration: CalibratedIntervals | None

    def predict(self, close: np.ndarray, split: str = "test") -> PredictionArrays:
        """Add OLS back in original normalized units (phase-15 operation order)."""
        if split not in ("train", "validation", "test"):
            raise ValueError("split must be train, validation or test")
        residual = self.train_result.data
        original = getattr(self.data, split)
        inputs, _ = _normalized_tensors(getattr(residual, split), residual)
        target = self.data.normalizer.normalize_targets(original.targets)
        prediction = predict_split(
            self.model, inputs, torch.from_numpy(target), self.config.batch_size,
            next(self.model.parameters()).device,
        )
        scale = residual.normalizer.target_scale / self.data.normalizer.target_scale
        return PredictionArrays(
            location=self.rv_ols.predict(close, original.end_bar)
            + prediction.location * scale,
            aleatoric_variance=prediction.aleatoric_variance * scale**2,
            epistemic_variance=prediction.epistemic_variance * scale**2,
            total_variance=prediction.total_variance * scale**2,
            target=target.astype(np.float64),
        )


def fit_rv6_residualizer(
    close: np.ndarray, anchors: np.ndarray, targets: np.ndarray,
) -> RvOls:
    """Fit phase-15 RV6 on TRAIN anchors and already-normalized train targets."""
    return fit_rv_ols(
        close, horizons_bars=RV6_HORIZONS, anchors=anchors, targets=targets,
    )


def make_residual_data(
    data: PreparedData, config: RunConfig, close: np.ndarray,
) -> tuple[PreparedData, RvOls]:
    """Residualize all splits, preserving inputs, anchors and gap metadata.

    OLS is fit only on normalized training targets. Subtract its normalized
    predictions times the ORIGINAL target scale, cast to float32, then refit
    the train-only normalizer. This raw-unit construction (no target center)
    exactly follows phase 8 ``DataBank.residual_vs``; it is not subtraction
    in normalized space. ``data`` may already carry augmented inputs.
    """
    if config.target_mode != "log_realized_volatility":
        raise ValueError("residual recipe requires log_realized_volatility targets")
    ols = fit_rv6_residualizer(
        close, data.train.end_bar,
        data.normalizer.normalize_targets(data.train.targets),
    )
    splits = {}
    for name in ("train", "validation", "test"):
        original = getattr(data, name)
        targets = original.targets - ols.predict(close, original.end_bar) * (
            data.normalizer.target_scale
        )
        splits[name] = replace(original, targets=targets.astype(np.float32))
    return replace(
        data, **splits,
        normalizer=Normalizer.fit(splits["train"].inputs, splits["train"].targets),
    ), ols


def train_residual_recipe(
    config: RunConfig, close: np.ndarray | MarketSeries, *,
    data: PreparedData | None = None,
    calibrate_tail_fraction: float | None = 0.5,
    conformal_levels: tuple[float, ...] = (0.5, 0.8, 0.95),
) -> ResidualRecipeResult:
    """Train the phase-15 residual-RV6 BNN, optionally calibrating test intervals.

    Pass a full ``MarketSeries`` to prepare data here, or a close array plus
    ``data=`` containing the six base OHLCV-return inputs and original targets.
    Close prices alone cannot reconstruct OHLCV windows or timestamp gaps.
    Four trailing RV columns are appended, just as phase-15's f10 arm does.
    Config must specify ten input features; optimization settings are explicit
    caller choices (see module docstring for the certified incumbent).
    ``calibrate_tail_fraction=None`` disables calibration. Otherwise validation
    z fits dispersion on its tail and conformal multipliers on all validation;
    neither sees test labels. Small datasets may require lower conformal levels.
    """
    if config.resolved_input_features != 10:
        raise ValueError("residual recipe requires input_features=10 (f10)")
    if isinstance(close, MarketSeries):
        if data is None:
            data = prepare_data(close, config)
        close = close.close
    if data is None:
        raise ValueError("close arrays require data=; otherwise pass a MarketSeries")
    splits = {}
    for name in ("train", "validation", "test"):
        split = getattr(data, name)
        if split.inputs.shape[-1] != 6:
            raise ValueError("data must contain the six base input features")
        columns = multi_scale_log_rv_features(
            close, horizons_bars=_F10_HORIZONS, anchors=split.end_bar,
        )
        stacked = np.broadcast_to(columns[:, None, :], (*split.inputs.shape[:2], 4))
        splits[name] = replace(
            split, inputs=np.concatenate((split.inputs, stacked.astype(np.float32)), axis=2),
        )
    original = replace(
        data, **splits,
        normalizer=Normalizer.fit(splits["train"].inputs, splits["train"].targets),
    )
    residual, ols = make_residual_data(original, config, close)
    trained = train_model(config, residual, close=close)
    result = ResidualRecipeResult(trained.model, config, original, ols, trained, None)
    if calibrate_tail_fraction is not None:
        validation, test = result.predict(close, "validation"), result.predict(close)
        z = (validation.target - validation.location) / np.sqrt(validation.total_variance)
        result = replace(result, calibration=calibrate_intervals(
            test.location, np.sqrt(test.total_variance), z,
            tail_fraction=calibrate_tail_fraction, levels=conformal_levels,
        ))
    return result
