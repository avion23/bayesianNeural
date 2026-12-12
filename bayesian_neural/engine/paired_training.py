"""Training and predictor delegation for paired return and volatility BNNs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from ..core import BackendName, ModelOutput, RunConfig, override_config
from ..core.paired import (
    JointForecastOutput,
    PairedReturnVolatilityModel,
    _as_batched_window,
    _extract_scalar,
    _require_positive_int,
    joint_output_from_model_outputs,
)
from ..market import (
    ExampleSplit,
    ExogenousSeries,
    InferenceWindow,
    MarketSeries,
    PreparedData,
    latest_window,
    prepare_data,
    window_feature_names_for_config,
)
from ..pricing.position import (
    DecisionPolicy,
    PositionAssessment,
    PositionSide,
    PositionSpec,
    ReturnForecast,
    assess_position,
)
from .checkpoint import BayesianPredictor, _resolve_static_feature_names
from .training import TrainingResult, _normalized_tensors, predict_split, train_model

_NATIVE_SPLIT_CHUNK = 16_384


def _predict_split_native(
    model: Any,
    split_data: ExampleSplit,
    data: PreparedData,
    *,
    chunk_size: int = _NATIVE_SPLIT_CHUNK,
) -> ModelOutput:
    from ..core.native_backend import NativePfpEngine

    count = len(split_data)
    if count == 0:
        raise ValueError("cannot predict an empty split")
    step = min(count, chunk_size)
    out_mean = np.empty(count, dtype=np.float32)
    out_ale = np.empty(count, dtype=np.float32)
    out_epi = np.empty(count, dtype=np.float32)
    out_tot = np.empty(count, dtype=np.float32)

    win_buf = np.empty((step, *split_data.inputs.shape[1:]), dtype=np.float32)
    has_static = model.num_static_features > 0
    if has_static:
        assert split_data.static_inputs is not None
        stat_buf: np.ndarray | None = np.empty(
            (step, split_data.static_inputs.shape[1]), dtype=np.float32
        )
    else:
        stat_buf = None

    engine = NativePfpEngine.from_pytorch_model(model, initial_batch_cap=step)
    try:
        for start in range(0, count, chunk_size):
            end = min(count, start + chunk_size)
            n = end - start
            win_chunk = data.normalizer.normalize_inputs(
                split_data.inputs[start:end], out=win_buf[:n]
            )
            if has_static:
                assert split_data.static_inputs is not None and stat_buf is not None
                stat_chunk: np.ndarray | None = data.normalizer.normalize_static(
                    split_data.static_inputs[start:end], out=stat_buf[:n]
                )
            else:
                stat_chunk = None
            engine.predict_into(
                win_chunk,
                stat_chunk,
                out_mean=out_mean[start:end],
                out_aleatoric=out_ale[start:end],
                out_epistemic=out_epi[start:end],
                out_total=out_tot[start:end],
            )
    finally:
        engine.close()

    return ModelOutput(
        mean=torch.from_numpy(out_mean),
        aleatoric_variance=torch.from_numpy(out_ale),
        epistemic_variance=torch.from_numpy(out_epi),
        total_variance=torch.from_numpy(out_tot),
    )


def _validate_paired_split_alignment(
    ret_split: ExampleSplit,
    vol_split: ExampleSplit,
    split_name: str,
) -> None:
    """Verify paired return and volatility splits share identical chronological anchors."""
    if len(ret_split) != len(vol_split):
        raise ValueError(
            f"paired split length mismatch for {split_name!r}: "
            f"return={len(ret_split)} vs vol={len(vol_split)}"
        )
    for field in ("start_bar", "end_bar", "target_end_bar", "end_time_ns"):
        if not np.array_equal(getattr(ret_split, field), getattr(vol_split, field)):
            raise ValueError(
                f"paired split {field} mismatch for {split_name!r}: "
                "return and volatility examples are not aligned"
            )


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

    def predict_split(
        self,
        split: str = "test",
        *,
        backend: BackendName = "auto",
    ) -> JointForecastOutput:
        """Predict raw joint moments on a chronological split without MC sampling."""
        if split not in ("train", "validation", "test"):
            raise ValueError("split must be 'train', 'validation', or 'test'")
        if backend not in ("auto", "torch", "native"):
            raise ValueError("predict_split supports 'auto', 'torch', or 'native'")
        ret_split = getattr(self.return_result.data, split)
        vol_split = getattr(self.vol_result.data, split)
        _validate_paired_split_alignment(ret_split, vol_split, split)

        ret_device = next(self.return_result.model.parameters()).device
        vol_device = next(self.vol_result.model.parameters()).device

        use_native = False
        if backend != "torch":
            from ..core.native_backend import is_native_available

            if backend == "native":
                if ret_device.type != "cpu" or vol_device.type != "cpu":
                    raise ValueError("backend='native' requires CPU models")
                if not is_native_available():
                    raise RuntimeError("Native C11 backend is unavailable")
                use_native = True
            elif ret_device.type == "cpu" and vol_device.type == "cpu" and is_native_available():
                use_native = True

        if use_native:
            ret_out = _predict_split_native(
                self.return_result.model, ret_split, self.return_result.data
            )
            vol_out = _predict_split_native(self.vol_result.model, vol_split, self.vol_result.data)
        else:
            ret_win, ret_static, ret_target = _normalized_tensors(
                ret_split, self.return_result.data
            )
            vol_win, vol_static, vol_target = _normalized_tensors(vol_split, self.vol_result.data)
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
        policy: DecisionPolicy | None = None,
        vol_window: InferenceWindow | None = None,
        exogenous: ExogenousSeries | None = None,
    ) -> PositionAssessment:
        """Assess a position on the latest market window or supplied InferenceWindow."""
        resolved_policy = DecisionPolicy() if policy is None else policy
        ret_predictor = BayesianPredictor(
            model=self.return_result.model,
            config=self.return_config,
            normalizer=self.return_result.data.normalizer,
            expected_interval_ns=self.return_result.data.expected_interval_ns,
            device=next(self.return_result.model.parameters()).device,
            static_feature_names=tuple(_resolve_static_feature_names(self.return_result)),
        )
        vol_predictor = BayesianPredictor(
            model=self.vol_result.model,
            config=self.vol_config,
            normalizer=self.vol_result.data.normalizer,
            expected_interval_ns=self.vol_result.data.expected_interval_ns,
            device=next(self.vol_result.model.parameters()).device,
            static_feature_names=tuple(_resolve_static_feature_names(self.vol_result)),
        )
        return predict_position_from_predictor(
            ret_predictor,
            vol_predictor,
            window_or_series,
            position=position,
            policy=resolved_policy,
            vol_window=vol_window,
            exogenous=exogenous,
        )


def joint_output_to_return_forecast(
    joint: JointForecastOutput,
    horizon: int | None = None,
    *,
    index: int = 0,
) -> ReturnForecast:
    """Convert one element of ``JointForecastOutput`` into a ``ReturnForecast``.

    ``return_aleatoric_variance`` stores ``E[sigma_H^2] = H * exp(mu_V + 0.5 * sigma_V^2)``
    in raw log-return units; ``ReturnForecast.aleatoric_variance`` receives this
    expected aleatoric variance directly so that normalized GH16 quadrature weights
    conserve ``aleatoric_variance`` and ``total_variance`` exactly.
    """
    if horizon is None:
        if joint.horizon is None:
            raise ValueError("horizon is required when JointForecastOutput.horizon is None")
        resolved_horizon = joint.horizon
    else:
        resolved_horizon = _require_positive_int(horizon, "horizon")
        if joint.horizon is not None and resolved_horizon != joint.horizon:
            raise ValueError(
                f"horizon mismatch: output={joint.horizon} vs requested={resolved_horizon}"
            )

    ret_mean = _extract_scalar(joint.return_mean, index, "return_mean")
    ret_ale = _extract_scalar(joint.return_aleatoric_variance, index, "return_aleatoric_variance")
    ret_epi = _extract_scalar(joint.return_epistemic_variance, index, "return_epistemic_variance")
    vol_std = _extract_scalar(joint.vol_log_var_std, index, "vol_log_var_std")
    return ReturnForecast(
        mean=ret_mean,
        aleatoric_variance=ret_ale,
        epistemic_variance=ret_epi,
        horizon=resolved_horizon,
        log_sigma_std=0.5 * vol_std,
    )


@torch.inference_mode()
def assess_paired_model_position(
    paired_model: PairedReturnVolatilityModel,
    window_x: torch.Tensor,
    static_x: torch.Tensor | None = None,
    *,
    position: PositionSpec,
    policy: DecisionPolicy | None = None,
    vol_window_x: torch.Tensor | None = None,
    vol_static_x: torch.Tensor | None = None,
) -> PositionAssessment:
    """Assess one position from a ``PairedReturnVolatilityModel`` without MC sampling."""
    resolved_policy = DecisionPolicy() if policy is None else policy
    ret_win, ret_static = _as_batched_window(window_x, static_x, "window_x")
    if ret_win.shape[0] != 1:
        raise ValueError(f"assess_position requires batch size 1, got {ret_win.shape[0]}")
    if vol_window_x is not None:
        v_win, v_stat = _as_batched_window(vol_window_x, vol_static_x, "vol_window_x")
        if v_win.shape[0] != 1:
            raise ValueError(
                f"assess_position requires vol_window_x batch size 1, got {v_win.shape[0]}"
            )
    else:
        v_win = None
        v_stat = (
            vol_static_x.unsqueeze(0)
            if vol_static_x is not None and vol_static_x.ndim == 1
            else vol_static_x
        )

    forecast_horizon = paired_model.horizon if paired_model._explicit_horizon else position.horizon
    was_training = paired_model.training
    paired_model.eval()
    try:
        joint = paired_model.forward_joint(
            ret_win,
            ret_static,
            vol_window_x=v_win,
            vol_static_x=v_stat,
            horizon=forecast_horizon,
        )
    finally:
        paired_model.train(was_training)

    forecast = joint_output_to_return_forecast(joint, horizon=forecast_horizon, index=0)
    return assess_position(position, forecast, resolved_policy)


def train_paired_model(
    market: MarketSeries,
    return_config: RunConfig,
    vol_config: RunConfig | None = None,
    *,
    return_data: PreparedData | None = None,
    vol_data: PreparedData | None = None,
    exogenous: ExogenousSeries | None = None,
    backend: BackendName = "auto",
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
        prepare_data(market, return_config, exogenous=exogenous)
        if return_data is None
        else return_data
    )
    vol_prepared = (
        prepare_data(market, resolved_vol_config, exogenous=exogenous)
        if vol_data is None
        else vol_data
    )
    for split_name in ("train", "validation", "test"):
        _validate_paired_split_alignment(
            getattr(ret_prepared, split_name),
            getattr(vol_prepared, split_name),
            split_name,
        )

    return_result = train_model(
        return_config,
        ret_prepared,
        close=market.close,
        backend=backend,
    )
    vol_result = train_model(
        resolved_vol_config,
        vol_prepared,
        close=market.close,
        backend=backend,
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
    if predictor.model.num_static_features > 0:
        norm_static: Any | None = predictor.normalizer.normalize_static(window.static_inputs)
    elif len(window.static_inputs) != 0:
        raise ValueError(f"expected 0 static features, got {len(window.static_inputs)}")
    else:
        norm_static = None
    return norm_win, norm_static


def _predictors_share_window_schema(
    return_predictor: BayesianPredictor,
    vol_predictor: BayesianPredictor,
) -> bool:
    return (
        window_feature_names_for_config(return_predictor.config)
        == window_feature_names_for_config(vol_predictor.config)
        and return_predictor.static_feature_names == vol_predictor.static_feature_names
        and return_predictor.exogenous_feature_names == vol_predictor.exogenous_feature_names
        and return_predictor.expected_interval_ns == vol_predictor.expected_interval_ns
        and return_predictor.config.window_size == vol_predictor.config.window_size
    )


def forecast_from_predictors(
    return_predictor: BayesianPredictor,
    vol_predictor_or_none: BayesianPredictor | None,
    window_or_series: MarketSeries | InferenceWindow,
    *,
    vol_window: InferenceWindow | None = None,
    exogenous: ExogenousSeries | None = None,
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
        return_predictor.validate_exogenous(exogenous)
        ret_win = latest_window(
            window_or_series,
            return_predictor.config,
            return_predictor.expected_interval_ns,
            exogenous=exogenous,
        )
    elif isinstance(window_or_series, InferenceWindow):
        if exogenous is not None:
            raise ValueError(
                "exogenous cannot be supplied when window_or_series is an InferenceWindow"
            )
        ret_win = window_or_series
    else:
        raise TypeError(
            "window_or_series must be MarketSeries or InferenceWindow, "
            f"got {type(window_or_series).__name__}"
        )

    norm_ret_win, norm_ret_static = _normalize_window_for_predictor(return_predictor, ret_win)
    ret_out = return_predictor.predict_normalized(norm_ret_win, norm_ret_static)

    if vol_predictor_or_none is None:
        scale = return_predictor.normalizer.target_scale
        mean = float(
            return_predictor.normalizer.denormalize_targets(
                np.asarray([float(ret_out.mean[0])], dtype=np.float64)
            )[0]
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
        vol_predictor_or_none.validate_exogenous(exogenous)
        if _predictors_share_window_schema(return_predictor, vol_predictor_or_none):
            v_win = ret_win
        else:
            v_win = latest_window(
                window_or_series,
                vol_predictor_or_none.config,
                vol_predictor_or_none.expected_interval_ns,
                exogenous=exogenous,
            )
    elif _predictors_share_window_schema(return_predictor, vol_predictor_or_none):
        v_win = ret_win
    else:
        raise ValueError(
            "vol_window is required when return_predictor and vol_predictor "
            "do not share an identical InferenceWindow schema"
        )

    norm_vol_win, norm_vol_static = _normalize_window_for_predictor(vol_predictor_or_none, v_win)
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
    return joint_output_to_return_forecast(joint, horizon=return_predictor.config.horizon, index=0)


def predict_position_from_predictor(
    return_predictor: BayesianPredictor,
    vol_predictor_or_none: BayesianPredictor | None,
    window_or_series: MarketSeries | InferenceWindow,
    *,
    position: PositionSpec | None = None,
    policy: DecisionPolicy | None = None,
    vol_window: InferenceWindow | None = None,
    exogenous: ExogenousSeries | None = None,
) -> PositionAssessment:
    """Assess a position using a return predictor and optional volatility predictor."""
    resolved_policy = DecisionPolicy() if policy is None else policy
    if position is None:
        if not isinstance(window_or_series, MarketSeries):
            raise ValueError("position is required when window_or_series is not a MarketSeries")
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
        exogenous=exogenous,
    )
    return assess_position(resolved_position, forecast, resolved_policy)


__all__ = [
    "PairedTrainingResult",
    "assess_paired_model_position",
    "forecast_from_predictors",
    "joint_output_to_return_forecast",
    "predict_position_from_predictor",
    "train_paired_model",
]
