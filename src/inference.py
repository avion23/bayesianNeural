import torch
import numpy as np
from .models import BNN
from .preprocessing import BitcoinPreprocessor
from .utils.general import sample_predictions


def _apply_zscore(x, stats):
    """Apply z-score normalization. Handles both old (median, iqr) tuple and
    new {"mean", "std"} dict formats from asset_stats."""
    if isinstance(stats, dict):
        mean = stats["mean"]
        std = stats["std"]
    else:
        mean, std = stats
    return (x - mean) / (std + 1e-8)


class BNNInference:
    def __init__(self, model, asset_stats, preprocessor=None):
        self.model = model.eval()
        self.asset_stats = asset_stats
        self.preprocessor = preprocessor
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
        model = BNN(
            window_size=config["window_size"],
            bnn_sizes=[hidden, hidden // 2, output_dim],
            prior_std=config.get("prior_std", 0.5),
            likelihood=config.get("likelihood", "mse"),
            num_features=config.get("num_features", 5),
            activation=config.get("activation", "leaky_relu"),
            rho_init=config.get("rho_init", -3.0),
        )
        model.load_state_dict(model_state_dict)
        model = model.to(device).eval()

        # Build a preprocessor that matches training config
        preprocessor = BitcoinPreprocessor(
            gamma=config.get("gamma", 0.997),
            horizon=config.get("horizon", 1710),
            target_mode=config.get("target_mode", "delayed_reward"),
        )

        return cls(model, asset_stats, preprocessor)

    def _prepare_inputs(self, x_price):
        if not isinstance(x_price, torch.Tensor):
            x_price = torch.tensor(x_price, dtype=torch.float32)

        if x_price.device != self.device:
            x_price = x_price.to(self.device)

        if x_price.dim() == 1:
            x_price = x_price.unsqueeze(0)

        return x_price

    def predict_with_uncertainty(self, x_price, n_samples=100):
        x_price = self._prepare_inputs(x_price)

        result = sample_predictions(
            self.model, x_price, n_samples=n_samples
        )

        return {
            "mean": result["mean"].item(),
            "std": result["total_std"].item(),
            "epistemic_std": result["epistemic_var"].sqrt().item(),
            "aleatoric_std": result["aleatoric_var"].sqrt().item(),
            "pred_interval_95": {
                "lower": result["pred_interval_95"]["lower"].item(),
                "upper": result["pred_interval_95"]["upper"].item()
            }
        }

    def predict(self, prices, window_size, asset_stats=None, n_samples=100):
        if asset_stats is None:
            asset_stats = self.asset_stats

        if self.preprocessor is None:
            self.preprocessor = BitcoinPreprocessor()

        # --- Pass 1: log-returns + robust normalization (median / IQR) ---
        robust_stats = asset_stats.get("input_stats_robust")
        if robust_stats is None:
            # Backward compat: old checkpoints may still have the tuple under
            # "input_stats" or inside a per-asset entry.
            raw = asset_stats.get("input_stats")
            if isinstance(raw, tuple):
                robust_stats = raw
            else:
                for v in asset_stats.values():
                    if isinstance(v, dict) and "input_stats" in v and isinstance(v["input_stats"], tuple):
                        robust_stats = v["input_stats"]
                        break
            if robust_stats is None:
                raise ValueError(
                    "No robust (median, iqr) stats found in asset_stats. "
                    "Expected 'input_stats_robust' key or a per-asset tuple."
                )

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

    def batch_predict(self, batch_prices, window_size, asset_stats=None, n_samples=100):
        results = []
        for prices in batch_prices:
            result = self.predict(prices, window_size, asset_stats, n_samples)
            results.append(result)
        return results

    def to_torchscript(self, window_size, num_features=5):
        example_input = torch.randn(1, window_size, num_features, device=self.device)

        traced_model = torch.jit.trace(self.model, example_input, strict=False)
        return traced_model
