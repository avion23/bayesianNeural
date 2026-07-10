import torch
import warnings
import torch.nn as nn
from .models import BNN
from .preprocessing import BitcoinPreprocessor
from .utils.general import sample_predictions
from .training.config import return_horizon_kwargs


class PFPExportWrapper(nn.Module):
    """Stable tuple contract for analytical exported inference."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        result = self.model.predict_with_pfp(x)
        df = result["student_t_df"].expand_as(result["mean"])
        return (
            result["mean"], result["p_up"], result["p_down"],
            result["total_std"], result["aleatoric_var"],
            result["epistemic_var"], result["student_t_scale"], df,
        )


def _apply_zscore(x, stats):
    """Apply z-score normalization. Handles both old (median, iqr) tuple and
    new {"mean", "std"} dict formats from asset_stats."""
    if isinstance(stats, dict):
        mean = stats["mean"]
        std = stats["std"]
    else:
        mean, std = stats
    return (x - mean) / (std + 1e-8)


def resolve_robust_stats(asset_stats: dict) -> tuple:
    """Extract robust (median, iqr) normalization stats from asset_stats dict.

    Tries 'input_stats_robust' first, then falls back to 'input_stats' tuple,
    then searches per-asset entries for a tuple.

    Returns:
        (median, iqr) tuple

    Raises:
        ValueError: if no robust stats found
    """
    robust_stats = asset_stats.get("input_stats_robust")
    if robust_stats is not None:
        return robust_stats

    raw = asset_stats.get("input_stats")
    if isinstance(raw, tuple):
        return raw

    for v in asset_stats.values():
        if isinstance(v, dict) and "input_stats" in v and isinstance(v["input_stats"], tuple):
            return v["input_stats"]

    raise ValueError(
        "No robust (median, iqr) stats found in asset_stats. "
        "Expected 'input_stats_robust' key or a per-asset tuple."
    )


def build_preprocessor_from_config(config: dict) -> BitcoinPreprocessor:
    """Construct a BitcoinPreprocessor matching a training config dict."""
    return BitcoinPreprocessor(
        gamma=config.get("gamma", 0.997),
        horizon=config.get("horizon", 1710),
        target_mode=config.get("target_mode", "delayed_reward"),
        target_price_col=config.get("target_price_col", "close"),
        use_enhanced_features=config.get("use_enhanced_features", False),
    )


class BNNInference:
    def __init__(self, model, asset_stats, preprocessor):
        """Thin inference wrapper. All dependencies are explicit.

        Args:
            model: loaded BNN model (in eval mode)
            asset_stats: dict with normalization stats
            preprocessor: BitcoinPreprocessor instance
        """
        self.model = model.eval()
        self.asset_stats = asset_stats
        self.preprocessor = preprocessor
        clip_bounds = asset_stats.get("return_clip_bounds")
        if clip_bounds is None:
            for value in asset_stats.values():
                if isinstance(value, dict) and value.get("return_clip_bounds") is not None:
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
                "inference will retain legacy window-fitted clipping semantics.",
                RuntimeWarning,
                stacklevel=2,
            )
        self.device = next(model.parameters()).device

    @classmethod
    def from_checkpoint(cls, path, device="cpu"):
        """Load a saved checkpoint and reconstruct BNNInference.

        Expected checkpoint keys: config, asset_stats, model_state_dict.
        """
        ckpt = torch.load(path, map_location=device, weights_only=False)
        config = ckpt["config"]
        asset_stats = ckpt["asset_stats"]
        model_state_dict = ckpt["model_state_dict"]

        # Rebuild BNN with the same architecture used during training
        output_dim = 2 if config.get("likelihood", "mse") == "gaussian" else 1
        hidden = config.get("hidden_size", 128)
        schema_version = int(config.get("model_schema_version", 1))
        horizon_kwargs = (
            return_horizon_kwargs(config)
            if schema_version >= 2 else
            {"horizon_steps": 1.0, "horizon_variance_steps": 1.0}
        )
        if schema_version < 2:
            warnings.warn(
                "Loading a legacy Gaussian checkpoint with unit horizon "
                "factors; retrain for unified Student-t semantics",
                UserWarning, stacklevel=2,
            )
        model = BNN(
            window_size=config["window_size"],
            bnn_sizes=[hidden, hidden // 2, output_dim],
            prior_std=config.get("prior_std", 0.5),
            likelihood=config.get("likelihood", "mse"),
            num_features=config.get("num_features", 5),
            activation=config.get("activation", "npn"),
            rho_init=config.get("rho_init", -3.0),
            **horizon_kwargs,
            student_t_df=config.get("student_t_df", 3.0),
            predict_mu=config.get("predict_mu", True),
        )
        model.load_state_dict(model_state_dict)
        model = model.to(device).eval()

        preprocessor = build_preprocessor_from_config(config)

        return cls(model, asset_stats, preprocessor)

    def _prepare_inputs(self, x_price):
        if not isinstance(x_price, torch.Tensor):
            x_price = torch.tensor(x_price, dtype=torch.float32)

        if x_price.device != self.device:
            x_price = x_price.to(self.device)

        if x_price.dim() == 1:
            x_price = x_price.unsqueeze(0)

        return x_price

    def predict_with_uncertainty(self, x_price, n_samples=None):
        x_price = self._prepare_inputs(x_price)

        result = sample_predictions(
            self.model, x_price, n_samples=n_samples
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
                "upper": result["pred_interval_95"]["upper"].item()
            }
        }

    def predict(self, prices, window_size, asset_stats=None, n_samples=None):
        if asset_stats is None:
            asset_stats = self.asset_stats

        if self.preprocessor is None:
            raise ValueError(
                "No preprocessor provided. Pass preprocessor= to __init__ "
                "or use from_checkpoint()."
            )

        robust_stats = resolve_robust_stats(asset_stats)

        x_tensor = self.preprocessor.preprocess_for_inference(
            prices, window_size, robust_stats
        )

        # --- Pass 2: z-score normalization (mean / std) ---
        zscore_stats = asset_stats.get("input_stats")
        if isinstance(zscore_stats, dict) and "mean" in zscore_stats:
            x_np = x_tensor.numpy()
            x_np = _apply_zscore(x_np, zscore_stats)
            x_tensor = torch.tensor(x_np, dtype=torch.float32)

        return self.predict_with_uncertainty(x_tensor, n_samples)

    def batch_predict(self, batch_prices, window_size, asset_stats=None, n_samples=None):
        return [
            self.predict(prices, window_size, asset_stats, n_samples)
            for prices in batch_prices
        ]

    def to_torchscript(self, window_size, num_features=5):
        example_input = torch.randn(1, window_size, num_features, device=self.device)
        return torch.jit.trace(PFPExportWrapper(self.model), example_input, strict=False)
