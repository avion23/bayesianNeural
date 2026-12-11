"""Residual-RV6 BNN composition and validation-fitted interval calibration."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import torch

from ..core import BayesianReturnModel, RunConfig
from ..market import (
    ExampleSplit,
    MarketSeries,
    Normalizer,
    PreparedData,
    RvOls,
    fit_rv_ols,
    multi_scale_log_rv_features,
    prepare_data,
)
from .calibration import CalibratedIntervals, calibrate_intervals
from .evaluation import PredictionArrays
from .training import TrainingResult, _normalized_tensors, predict_split, train_model

RV6_HORIZONS = (61, 183, 549, 1647, 2745, 12078)
_F10_HORIZONS = (61, 549, 2745, 12078)


@dataclass(frozen=True)
class ResidualRecipeResult:
    """Fitted residual recipe; ``data`` has original targets and f10 inputs."""

    model: BayesianReturnModel
    config: RunConfig
    data: PreparedData
    rv_ols: RvOls
    train_result: TrainingResult
    calibration: CalibratedIntervals | None

    def predict(self, close: np.ndarray, split: str = "test") -> PredictionArrays:
        """Add OLS back in original normalized target units."""
        if split not in ("train", "validation", "test"):
            raise ValueError("split must be train, validation or test")
        residual = self.train_result.data
        original = getattr(self.data, split)
        inputs, static_inputs, _ = _normalized_tensors(
            getattr(residual, split), residual
        )
        target = self.data.normalizer.normalize_targets(original.targets)
        prediction = predict_split(
            self.model,
            inputs,
            torch.from_numpy(target),
            self.config.batch_size,
            next(self.model.parameters()).device,
            static_inputs=static_inputs,
        )
        scale = residual.normalizer.target_scale / self.data.normalizer.target_scale
        offset = residual.normalizer.target_center / self.data.normalizer.target_scale
        return PredictionArrays(
            location=self.rv_ols.predict(close, original.end_bar)
            + prediction.location * scale
            + offset,
            aleatoric_variance=prediction.aleatoric_variance * scale**2,
            epistemic_variance=prediction.epistemic_variance * scale**2,
            total_variance=prediction.total_variance * scale**2,
            target=target.astype(np.float64),
        )


def fit_rv6_residualizer(
    close: np.ndarray,
    anchors: np.ndarray,
    targets: np.ndarray,
    *,
    horizons_bars: tuple[int, ...] = RV6_HORIZONS,
) -> RvOls:
    """Fit multi-scale RV OLS on TRAIN anchors and normalized train targets."""
    return fit_rv_ols(
        close,
        horizons_bars=horizons_bars,
        anchors=anchors,
        targets=targets,
    )


def make_residual_data(
    data: PreparedData,
    config: RunConfig,
    close: np.ndarray,
    *,
    horizons_bars: tuple[int, ...] = RV6_HORIZONS,
) -> tuple[PreparedData, RvOls]:
    """Residualize all splits against train-only OLS, preserving metadata."""
    if config.target_mode != "log_realized_volatility":
        raise ValueError("residual recipe requires log_realized_volatility targets")
    ols = fit_rv6_residualizer(
        close,
        data.train.end_bar,
        data.normalizer.normalize_targets(data.train.targets),
        horizons_bars=horizons_bars,
    )
    splits = {}
    for name in ("train", "validation", "test"):
        original = getattr(data, name)
        ols_raw = data.normalizer.denormalize_targets(
            ols.predict(close, original.end_bar)
        )
        targets = original.targets - ols_raw
        splits[name] = replace(original, targets=targets.astype(np.float32))
    return replace(
        data,
        **splits,
        normalizer=Normalizer.fit(
            splits["train"].inputs,
            splits["train"].targets,
            static_inputs=splits["train"].static_inputs,
            center_targets=False,
        ),
    ), ols


def _slice_split(split: ExampleSplit, sl: slice) -> ExampleSplit:
    return ExampleSplit(
        inputs=np.ascontiguousarray(split.inputs[sl]),
        targets=np.ascontiguousarray(split.targets[sl]),
        start_bar=np.ascontiguousarray(split.start_bar[sl]),
        end_bar=np.ascontiguousarray(split.end_bar[sl]),
        target_end_bar=np.ascontiguousarray(split.target_end_bar[sl]),
        end_time_ns=np.ascontiguousarray(split.end_time_ns[sl]),
        static_inputs=(
            None
            if split.static_inputs is None
            else np.ascontiguousarray(split.static_inputs[sl])
        ),
    )


def train_residual_recipe(
    config: RunConfig,
    close: np.ndarray | MarketSeries,
    *,
    data: PreparedData | None = None,
    calibrate_tail_fraction: float | None = 0.5,
    conformal_levels: tuple[float, ...] = (0.5, 0.8, 0.95),
) -> ResidualRecipeResult:
    """Train the residual-RV6 BNN and optionally calibrate test intervals.

    When ``calibrate_tail_fraction`` is in ``(0, 1)``, the validation split is
    partitioned chronologically into a disjoint prefix for checkpoint selection
    and a strictly held-out suffix for split-conformal calibration.
    """
    if config.resolved_input_features != 10:
        raise ValueError("residual recipe requires input_features=10 (f10)")
    if calibrate_tail_fraction is not None and not (
        0.0 < calibrate_tail_fraction <= 1.0
    ):
        raise ValueError("calibrate_tail_fraction must be in (0, 1]")
    if isinstance(close, MarketSeries):
        if data is None:
            base_cfg = replace(
                config,
                input_features=0,
                rv_horizons=(),
                gk_horizons=(),
                semivariance_horizons=(),
            )
            data = prepare_data(close, base_cfg)
        close = close.close
    if data is None:
        raise ValueError("close arrays require data=; otherwise pass a MarketSeries")
    splits = {}
    for name in ("train", "validation", "test"):
        split = getattr(data, name)
        if split.inputs.shape[-1] == 10:
            splits[name] = split
            continue
        if split.inputs.shape[-1] != 6:
            raise ValueError("data must contain 6 base or 10 augmented input features")
        columns = multi_scale_log_rv_features(
            close,
            horizons_bars=_F10_HORIZONS,
            anchors=split.end_bar,
        )
        stacked = np.broadcast_to(columns[:, None, :], (*split.inputs.shape[:2], 4))
        splits[name] = replace(
            split,
            inputs=np.concatenate((split.inputs, stacked.astype(np.float32)), axis=2),
        )
    original = replace(
        data,
        **splits,
        normalizer=Normalizer.fit(
            splits["train"].inputs,
            splits["train"].targets,
            static_inputs=splits["train"].static_inputs,
            center_targets=True,
        ),
    )
    residual, ols = make_residual_data(original, config, close)
    n_val = len(residual.validation)
    cal_start = 0
    train_data = residual
    if (
        calibrate_tail_fraction is not None
        and calibrate_tail_fraction < 1.0
        and n_val >= 2
    ):
        cal_count = max(1, min(n_val - 1, int(math.ceil(calibrate_tail_fraction * n_val))))
        cal_start = n_val - cal_count
        train_data = replace(
            residual, validation=_slice_split(residual.validation, slice(0, cal_start))
        )
    trained = train_model(config, train_data, close=close)
    trained_full = replace(trained, data=residual)
    result = ResidualRecipeResult(
        trained_full.model, config, original, ols, trained_full, None
    )
    if calibrate_tail_fraction is not None:
        validation, test = result.predict(close, "validation"), result.predict(close)
        z = (validation.target - validation.location) / np.sqrt(
            validation.total_variance
        )
        result = replace(
            result,
            calibration=calibrate_intervals(
                test.location,
                np.sqrt(test.total_variance),
                z[cal_start:],
                tail_fraction=1.0,
                levels=conformal_levels,
            ),
        )
    return result
