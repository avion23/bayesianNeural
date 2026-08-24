"""Checkpoint loading and deterministic analytical inference."""
from __future__ import annotations

import warnings

import torch
import torch.nn as nn

from .bayesian_last_layer import MODEL_SCHEMA_VERSION, MODEL_TYPE
from .model_builder import build_model
from .preprocessing import BitcoinPreprocessor


class PFPExportWrapper(nn.Module):
    """Stable tuple contract for exported analytical inference."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        result = self.model.predict_with_pfp(x)
        df = result["student_t_df"].expand_as(result["mean"])
        return (
            result["mean"],
            result["p_up"],
            result["p_down"],
            result["total_std"],
            result["aleatoric_var"],
            result["epistemic_var"],
            result["student_t_scale"],
            df,
        )


def _apply_zscore(x, stats):
    if isinstance(stats, dict):
        mean = stats["mean"]
        std = stats["std"]
    else:
        mean, std = stats
    return (x - mean) / (std + 1e-8)


def resolve_robust_stats(asset_stats: dict) -> tuple:
    robust_stats = asset_stats.get("input_stats_robust")
    if robust_stats is not None:
        return robust_stats

    raw = asset_stats.get("input_stats")
    if isinstance(raw, tuple):
        return raw

    for value in asset_stats.values():
        if (
            isinstance(value, dict)
            and "input_stats" in value
            and isinstance(value["input_stats"], tuple)
        ):
            return value["input_stats"]

    raise ValueError(
        "No robust (median, iqr) stats found in asset_stats. Expected "
        "'input_stats_robust' or a per-asset tuple."
    )


def build_preprocessor_from_config(config: dict) -> BitcoinPreprocessor:
    return BitcoinPreprocessor(
        gamma=config.get("gamma", 0.997),
        horizon=config.get("horizon", 1710),
        target_mode=config.get("target_mode", "forward_return"),
        target_price_col=config.get("target_price_col", "close"),
        use_enhanced_features=config.get("use_enhanced_features", False),
    )


def _validate_checkpoint_schema(config: dict) -> None:
    schema = int(config.get("model_schema_version", 1))
    model_type = config.get("model_type")
    if schema != MODEL_SCHEMA_VERSION or model_type != MODEL_TYPE:
        raise ValueError(
            "Legacy full-ADF checkpoints are not compatible with the canonical "
            "Bayesian-last-layer model. Retrain with model_schema_version=3."
        )


class BNNInference:
    def __init__(self, model, asset_stats, preprocessor):
        self.model = model.eval()
        self.asset_stats = asset_stats
        self.preprocessor = preprocessor
        clip_bounds = asset_stats.get("return_clip_bounds")
        if clip_bounds is None:
            for value in asset_stats.values():
                if (
                    isinstance(value, dict)
                    and value.get("return_clip_bounds") is not None
                ):
                    clip_bounds = value["return_clip_bounds"]
                    break
        if clip_bounds is not None:
            self.preprocessor._return_clip_bounds = tuple(
                value.copy() if hasattr(value, "copy") else value
                for value in clip_bounds
            )
        else:
            warnings.warn(
                "Checkpoint lacks train-fitted return clipping bounds; raw-price "
                "inference will fit clipping to the supplied window.",
                RuntimeWarning,
                stacklevel=2,
            )
        self.device = next(model.parameters()).device

    @classmethod
    def from_checkpoint(cls, path, device="cpu"):
        checkpoint = torch.load(
            path, map_location=device, weights_only=False
        )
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
        if x_price.dim() == 1:
            x_price = x_price.unsqueeze(0)
        return x_price

    def predict_distribution(self, x_price):
        """Return one deterministic analytical posterior prediction."""
        x_price = self._prepare_inputs(x_price)
        result = self.model.predict_with_pfp(x_price)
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

    def predict_with_uncertainty(self, x_price):
        return self.predict_distribution(x_price)

    def predict(self, prices, window_size, asset_stats=None):
        if asset_stats is None:
            asset_stats = self.asset_stats
        robust_stats = resolve_robust_stats(asset_stats)
        x_tensor = self.preprocessor.preprocess_for_inference(
            prices, window_size, robust_stats
        )

        zscore_stats = asset_stats.get("input_stats")
        if isinstance(zscore_stats, dict) and "mean" in zscore_stats:
            x_array = _apply_zscore(x_tensor.numpy(), zscore_stats)
            x_tensor = torch.tensor(x_array, dtype=torch.float32)
        return self.predict_distribution(x_tensor)

    def batch_predict(self, batch_prices, window_size, asset_stats=None):
        return [
            self.predict(prices, window_size, asset_stats)
            for prices in batch_prices
        ]

    def to_torchscript(self):
        example_input = torch.randn(
            1,
            self.model.window_size,
            self.model.num_features,
            device=self.device,
        )
        return torch.jit.trace(
            PFPExportWrapper(self.model), example_input, strict=False
        )
