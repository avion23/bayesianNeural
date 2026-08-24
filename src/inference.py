"""Checkpoint loading and deterministic analytical inference."""
from __future__ import annotations

import torch
import torch.nn as nn

from canonical_bnn import student_t_direction_probability

from .bayesian_last_layer import MODEL_SCHEMA_VERSION, MODEL_TYPE
from .model_builder import build_model
from .preprocessing import BitcoinPreprocessor
from .target_distribution import denormalize_predictive_distribution


class PFPExportWrapper(nn.Module):
    """Stable raw-return tuple contract for exported inference."""

    def __init__(self, model, target_median: float, target_iqr: float):
        super().__init__()
        if target_iqr <= 0.0:
            raise ValueError("target_iqr must be positive")
        self.model = model
        self.register_buffer("target_median", torch.tensor(float(target_median)))
        self.register_buffer("target_iqr", torch.tensor(float(target_iqr)))

    def forward(self, x):
        result = self.model.predict_with_pfp(x, include_intervals=False)
        location = result["location"] * self.target_iqr + self.target_median
        scale = result["student_t_scale"] * self.target_iqr
        p_up, p_down = student_t_direction_probability(
            location, scale, result["student_t_df"]
        )
        variance_factor = self.target_iqr.square()
        df = result["student_t_df"].expand_as(location)
        return (
            location,
            p_up,
            p_down,
            result["total_std"] * self.target_iqr,
            result["aleatoric_var"] * variance_factor,
            result["epistemic_var"] * variance_factor,
            scale,
            df,
        )


def _stats_pair(value, name):
    if value is None:
        raise ValueError(f"missing {name}")
    if hasattr(value, "median") and hasattr(value, "iqr"):
        return value.median, value.iqr
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return value[0], value[1]
    raise ValueError(f"{name} must be a (median, iqr) pair")


def _asset_records(asset_stats: dict) -> dict[str, dict]:
    return {
        key: value
        for key, value in asset_stats.items()
        if isinstance(value, dict) and value.get("target_stats") is not None
    }


def resolve_asset_stats(asset_stats: dict, asset_name: str | None = None) -> dict:
    if asset_name is not None:
        try:
            record = asset_stats[asset_name]
        except KeyError as error:
            raise ValueError(f"unknown asset_name: {asset_name}") from error
        if not isinstance(record, dict):
            raise ValueError(f"asset stats for {asset_name} are invalid")
        return record

    if asset_stats.get("target_stats") is not None:
        return asset_stats
    records = _asset_records(asset_stats)
    if len(records) != 1:
        raise ValueError(
            "asset_name is required when a checkpoint contains multiple assets"
        )
    return next(iter(records.values()))


def resolve_robust_stats(asset_record: dict) -> tuple:
    robust = asset_record.get("input_stats_robust")
    if robust is None:
        robust = asset_record.get("input_stats")
    return _stats_pair(robust, "robust input statistics")


def resolve_target_stats(asset_record: dict) -> tuple[float, float]:
    median, iqr = _stats_pair(
        asset_record.get("target_stats_robust", asset_record.get("target_stats")),
        "target statistics",
    )
    median = float(median)
    iqr = float(iqr)
    if iqr <= 0.0:
        raise ValueError("target IQR must be positive")
    return median, iqr


def _zscore_stats(asset_stats: dict) -> tuple:
    value = asset_stats.get("input_stats_zscore", asset_stats.get("input_stats"))
    if not isinstance(value, dict) or "mean" not in value or "std" not in value:
        raise ValueError("checkpoint lacks train-fitted input z-score statistics")
    return value["mean"], value["std"]


def _apply_zscore(x: torch.Tensor, stats: tuple) -> torch.Tensor:
    mean, std = stats
    mean = torch.as_tensor(mean, dtype=x.dtype, device=x.device)
    std = torch.as_tensor(std, dtype=x.dtype, device=x.device)
    if torch.any(std <= 0.0):
        raise ValueError("input standard deviations must be positive")
    return (x - mean) / std


def build_preprocessor_from_config(config: dict) -> BitcoinPreprocessor:
    return BitcoinPreprocessor(
        gamma=config.get("gamma", 1.0),
        horizon=config.get("horizon", 5),
        target_mode=config.get("target_mode", "forward_return"),
        target_price_col=config.get("target_price_col", "close"),
        use_enhanced_features=config.get("use_enhanced_features", False),
    )


def _validate_checkpoint_schema(config: dict) -> None:
    schema = int(config.get("model_schema_version", 1))
    model_type = config.get("model_type")
    if schema != MODEL_SCHEMA_VERSION or model_type != MODEL_TYPE:
        raise ValueError(
            "Checkpoint is not compatible with the canonical full-covariance "
            f"Bayesian last layer. Retrain with model_schema_version="
            f"{MODEL_SCHEMA_VERSION}."
        )


class BNNInference:
    def __init__(self, model, asset_stats, preprocessor):
        self.model = model.eval()
        self.asset_stats = asset_stats
        self.preprocessor = preprocessor
        self.device = next(model.parameters()).device

    @classmethod
    def from_checkpoint(cls, path, device="cpu"):
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        config = checkpoint["config"]
        _validate_checkpoint_schema(config)
        model = build_model(config).to(device)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        preprocessor = build_preprocessor_from_config(config)
        return cls(model, checkpoint["asset_stats"], preprocessor)

    def _prepare_inputs(self, x_price):
        if not isinstance(x_price, torch.Tensor):
            x_price = torch.tensor(x_price, dtype=torch.float32)
        x_price = x_price.to(self.device, dtype=torch.float32)
        if x_price.dim() == 2:
            x_price = x_price.unsqueeze(0)
        if x_price.dim() != 3 or x_price.shape[0] != 1:
            raise ValueError("inference expects one [window, feature] input")
        return x_price

    def predict_distribution(
        self,
        x_price,
        *,
        target_median: float,
        target_iqr: float,
    ):
        """Predict one distribution in raw log-return units."""
        x_price = self._prepare_inputs(x_price)
        normalized = self.model.predict_with_pfp(x_price)
        result = denormalize_predictive_distribution(
            normalized, target_median, target_iqr
        )
        return {
            "mean": result["mean"].item(),
            "std": result["total_std"].item(),
            "p_up": result["p_up"].item(),
            "p_down": result["p_down"].item(),
            "student_t_df": result["student_t_df"].item(),
            "student_t_scale": result["student_t_scale"].item(),
            "epistemic_std": result["epistemic_var"].sqrt().item(),
            "aleatoric_std": result["aleatoric_var"].sqrt().item(),
            "pred_interval_95": {
                "lower": result["pred_interval_95"]["lower"].item(),
                "upper": result["pred_interval_95"]["upper"].item(),
            },
        }

    def predict(self, prices, window_size, asset_name=None):
        asset_record = resolve_asset_stats(self.asset_stats, asset_name)
        clip_bounds = asset_record.get(
            "return_clip_bounds", self.asset_stats.get("return_clip_bounds")
        )
        if clip_bounds is None:
            raise ValueError("checkpoint lacks train-fitted return clipping bounds")
        self.preprocessor._return_clip_bounds = tuple(
            value.copy() if hasattr(value, "copy") else value
            for value in clip_bounds
        )

        robust_stats = resolve_robust_stats(asset_record)
        x_tensor = self.preprocessor.preprocess_for_inference(
            prices, window_size, robust_stats
        )
        x_tensor = _apply_zscore(x_tensor, _zscore_stats(self.asset_stats))
        target_median, target_iqr = resolve_target_stats(asset_record)
        return self.predict_distribution(
            x_tensor,
            target_median=target_median,
            target_iqr=target_iqr,
        )

    def batch_predict(self, batch_prices, window_size, asset_name=None):
        return [
            self.predict(prices, window_size, asset_name)
            for prices in batch_prices
        ]

    def to_torchscript(self, asset_name=None):
        asset_record = resolve_asset_stats(self.asset_stats, asset_name)
        target_median, target_iqr = resolve_target_stats(asset_record)
        example_input = torch.zeros(
            1,
            self.model.window_size,
            self.model.num_features,
            device=self.device,
        )
        wrapper = PFPExportWrapper(
            self.model, target_median, target_iqr
        ).to(self.device)
        return torch.jit.trace(wrapper, example_input, strict=False)
