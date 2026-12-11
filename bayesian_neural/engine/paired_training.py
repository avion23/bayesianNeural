"""Training and predictor delegation for paired return and volatility BNNs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from ..core import ModelOutput, RunConfig, override_config
from ..core.paired import (
    JointForecastOutput,
    PairedReturnVolatilityModel,
    joint_output_from_model_outputs,
)
from ..market import InferenceWindow, MarketSeries, PreparedData, latest_window, prepare_data
from ..pricing.position import (
    DecisionPolicy,
    PositionAssessment,
    PositionSide,
    PositionSpec,
    ReturnForecast,
    assess_position,
)
from .checkpoint import BayesianPredictor
from .progress import ProgressStore
from .training import TrainingResult, _normalized_tensors, predict_split, train_model


@dataclass(frozen=True, slots=True)
class PairedTrainingResult:
    """Result of training paired horizon-return and log-realized-volatility BNNs."""

    paired_model: PairedReturnVolatilityModel
    return_result: TrainingResult
    vol_result: TrainingResult
    return_config: RunConfig
    vol_config: RunConfig

    def summary(self) -> dict[str, Any]:
        return {
            "horizon": self.return_config.horizon,
            "return": self.return_result.summary(),
            "volatility": self.vol_result.summary(),
        }

    def predict_split(self, split: str = "test") -> JointForecastOutput:
        """Predict raw joint moments on a chronological split without MC sampling."""
        if split not in ("train", "validation", "test"):
            raise ValueError("split must be 'train', 'validation', or 'test'")
        ret_split = getattr(self.return_result.data, split)
        vol_split = getattr(self.vol_result.data, split)
        if len(ret_split) != len(vol_split):
            raise ValueError(
                f"paired split length mismatch for {split!r}: "
                f"return={len(ret_split)} vs vol={len(vol_split)}"
            )

        ret_win, ret_static, ret_target = _normalized_tensors(
            ret_split, self.return_result.data
        )
        vol_win, vol_static, vol_target = _normalized_tensors(
            vol_split, self.vol_result.data
        )
        ret_device = next(self.return_result.model.parameters()).device
        vol_device = next(self.vol_result.model.parameters()).device

        ret_pred = predict_split(
            self.return_result.model,
            ret_win,
            ret_target,
            self.return_config.batch_size,
            ret_device,
            static_inputs=ret_static,
        )
        vol_pred = predict_split(
            self.vol_result.model,
            vol_win,
            vol_target,
            self.vol_config.batch_size,
            vol_device,
            static_inputs=vol_static,
        )
        ret_out = ModelOutput(
            mean=torch.from_numpy(ret_pred.location),
            aleatoric_variance=torch.from_numpy(ret_pred.aleatoric_variance),
            epistemic_variance=torch.from_numpy(ret_pred.epistemic_variance),
            total_variance=torch.from_numpy(ret_pred.total_variance),
        )
        vol_out = ModelOutput(
            mean=torch.from_numpy(vol_pred.location),
            aleatoric_variance=torch.from_numpy(vol_pred.aleatoric_variance),
            epistemic_variance=torch.from_numpy(vol_pred.epistemic_variance),
            total_variance=torch.from_numpy(vol_pred.total_variance),
        )
        return joint_output_from_model_outputs(
            ret_out,
            vol_out,
            horizon=self.return_config.horizon,
            return_target_scale=self.return_result.data.normalizer.target_scale,
            return_target_center=self.return_result.data.normalizer.target_center,
            vol_target_scale=self.vol_result.data.normalizer.target_scale,
            vol_target_center=self.vol_result.data.normalizer.target_center,
        )

    def assess_position(
        self,
        window_or_series: MarketSeries | InferenceWindow,
        *,
        position: PositionSpec | None = None,
        policy: DecisionPolicy = DecisionPolicy(),
        vol_window: InferenceWindow | None = None,
    ) -> PositionAssessment:
        """Assess a position on the latest market window or supplied InferenceWindow."""
        ret_predictor = BayesianPredictor(
            model=self.return_result.model,
            config=self.return_config,
            normalizer=self.return_result.data.normalizer,
            expected_interval_ns=self.return_result.data.expected_interval_ns,
            device=next(self.return_result.model.parameters()).device,
        )
        vol_predictor = BayesianPredictor(
            model=self.vol_result.model,
            config=self.vol_config,
            normalizer=self.vol_result.data.normalizer,
            expected_interval_ns=self.vol_result.data.expected_interval_ns,
            device=next(self.vol_result.model.parameters()).device,
        )
        return predict_position_from_predictor(
            ret_predictor,
            vol_predictor,
            window_or_series,
            position=position,
            policy=policy,
            vol_window=vol_window,
        )


def train_paired_model(
    market: MarketSeries,
    return_config: RunConfig,
    vol_config: RunConfig | None = None,
    *,
    return_data: PreparedData | None = None,
    vol_data: PreparedData | None = None,
    return_progress: ProgressStore | str | Path | None = None,
    vol_progress: ProgressStore | str | Path | None = None,
    resume: bool = False,
) -> PairedTrainingResult:
    """Train paired horizon-return and log-realized-volatility BNNs with raw unscaling."""
    if return_config.target_mode != "horizon_return":
        raise ValueError(
            f"return_config must have target_mode='horizon_return', got {return_config.target_mode!r}"
        )
    resolved_vol_config = (
        override_config(return_config, target_mode="log_realized_volatility")
        if vol_config is None
        else vol_config
    )
    if resolved_vol_config.target_mode != "log_realized_volatility":
        raise ValueError(
            "vol_config must have target_mode='log_realized_volatility', "
            f"got {resolved_vol_config.target_mode!r}"
        )
    if resolved_vol_config.horizon != return_config.horizon:
        raise ValueError(
            f"horizon mismatch: return_config={return_config.horizon} vs "
            f"vol_config={resolved_vol_config.horizon}"
        )

    ret_prepared = (
        prepare_data(market, return_config) if return_data is None else return_data
    )
    vol_prepared = (
        prepare_data(market, resolved_vol_config) if vol_data is None else vol_data
    )

    return_result = train_model(
        return_config,
        ret_prepared,
        close=market.close,
        progress=return_progress,
        resume=resume,
    )
    vol_result = train_model(
        resolved_vol_config,
        vol_prepared,
        close=market.close,
        progress=vol_progress,
        resume=resume,
    )

    paired_model = PairedReturnVolatilityModel(
        return_model=return_result.model,
        vol_model=vol_result.model,
        horizon=return_config.horizon,
        return_target_scale=return_result.data.normalizer.target_scale,
        return_target_center=return_result.data.normalizer.target_center,
        vol_target_scale=vol_result.data.normalizer.target_scale,
        vol_target_center=vol_result.data.normalizer.target_center,
    )
    paired_model.eval()
    return PairedTrainingResult(
        paired_model=paired_model,
        return_result=return_result,
        vol_result=vol_result,
        return_config=return_config,
        vol_config=resolved_vol_config,
    )


def _normalize_window_for_predictor(
    predictor: BayesianPredictor,
    window: InferenceWindow,
) -> tuple[Any, Any | None]:
    norm_win = predictor.normalizer.normalize_inputs(window.inputs)
    norm_static = (
        predictor.normalizer.normalize_static(window.static_inputs)
        if predictor.config.resolved_static_features > 0
        else None
    )
    return norm_win, norm_static


def forecast_from_predictors(
    return_predictor: BayesianPredictor,
    vol_predictor_or_none: BayesianPredictor | None,
    window_or_series: MarketSeries | InferenceWindow,
    *,
    vol_window: InferenceWindow | None = None,
) -> ReturnForecast:
    """Produce a raw-unit ``ReturnForecast`` from a return predictor and optional vol predictor."""
    if return_predictor.config.target_mode != "horizon_return":
        raise ValueError(
            "return_predictor must have target_mode='horizon_return', "
            f"got {return_predictor.config.target_mode!r}"
        )
    if vol_predictor_or_none is not None:
        if vol_predictor_or_none.config.target_mode != "log_realized_volatility":
            raise ValueError(
                "vol_predictor must have target_mode='log_realized_volatility', "
                f"got {vol_predictor_or_none.config.target_mode!r}"
            )
        if vol_predictor_or_none.config.horizon != return_predictor.config.horizon:
            raise ValueError(
                f"horizon mismatch: return_predictor={return_predictor.config.horizon} "
                f"vs vol_predictor={vol_predictor_or_none.config.horizon}"
            )

    if isinstance(window_or_series, MarketSeries):
        ret_win = latest_window(
            window_or_series,
            return_predictor.config,
            return_predictor.expected_interval_ns,
        )
    elif isinstance(window_or_series, InferenceWindow):
        ret_win = window_or_series
    else:
        raise TypeError(
            "window_or_series must be MarketSeries or InferenceWindow, "
            f"got {type(window_or_series).__name__}"
        )

    norm_ret_win, norm_ret_static = _normalize_window_for_predictor(
        return_predictor, ret_win
    )
    ret_out = return_predictor.predict_normalized(norm_ret_win, norm_ret_static)

    if vol_predictor_or_none is None:
        scale = return_predictor.normalizer.target_scale
        mean = float(
            return_predictor.normalizer.denormalize_targets(float(ret_out.mean[0]))
        )
        ale_var = float(ret_out.aleatoric_variance[0]) * (scale * scale)
        epi_var = float(ret_out.epistemic_variance[0]) * (scale * scale)
        return ReturnForecast(
            mean=mean,
            aleatoric_variance=ale_var,
            epistemic_variance=epi_var,
            horizon=return_predictor.config.horizon,
            log_sigma_std=0.0,
        )

    if vol_window is not None:
        v_win = vol_window
    elif isinstance(window_or_series, MarketSeries):
        v_win = latest_window(
            window_or_series,
            vol_predictor_or_none.config,
            vol_predictor_or_none.expected_interval_ns,
        )
    else:
        v_win = ret_win

    norm_vol_win, norm_vol_static = _normalize_window_for_predictor(
        vol_predictor_or_none, v_win
    )
    vol_out = vol_predictor_or_none.predict_normalized(norm_vol_win, norm_vol_static)

    joint = joint_output_from_model_outputs(
        ret_out,
        vol_out,
        horizon=return_predictor.config.horizon,
        return_target_scale=return_predictor.normalizer.target_scale,
        return_target_center=return_predictor.normalizer.target_center,
        vol_target_scale=vol_predictor_or_none.normalizer.target_scale,
        vol_target_center=vol_predictor_or_none.normalizer.target_center,
    )
    return joint.to_return_forecast(horizon=return_predictor.config.horizon, index=0)


def predict_position_from_predictor(
    return_predictor: BayesianPredictor,
    vol_predictor_or_none: BayesianPredictor | None,
    window_or_series: MarketSeries | InferenceWindow,
    *,
    position: PositionSpec | None = None,
    policy: DecisionPolicy = DecisionPolicy(),
    vol_window: InferenceWindow | None = None,
) -> PositionAssessment:
    """Assess a position using a return predictor and optional volatility predictor."""
    if position is None:
        if not isinstance(window_or_series, MarketSeries):
            raise ValueError(
                "position is required when window_or_series is not a MarketSeries"
            )
        last_close = float(window_or_series.close[-1])
        resolved_position = PositionSpec(
            side=PositionSide.FLAT,
            size=1.0,
            entry_price=last_close,
            current_price=last_close,
            horizon=return_predictor.config.horizon,
        )
    else:
        resolved_position = position

    forecast = forecast_from_predictors(
        return_predictor,
        vol_predictor_or_none,
        window_or_series,
        vol_window=vol_window,
    )
    return assess_position(resolved_position, forecast, policy)


__all__ = [
    "PairedTrainingResult",
    "forecast_from_predictors",
    "predict_position_from_predictor",
    "train_paired_model",
]
