import torch
import numpy as np
from .models import BNN
from .preprocessing import BitcoinPreprocessor
from .utils.general import sample_predictions


class BNNInference:
    def __init__(self, model, asset_stats, preprocessor=None):
        self.model = model.eval()
        self.asset_stats = asset_stats
        self.preprocessor = preprocessor
        self.device = next(model.parameters()).device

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
        
        input_stats = asset_stats.get("input_stats")
        if input_stats is None:
            raise ValueError("input_stats not found in asset_stats")
        
        if self.preprocessor is None:
            self.preprocessor = BitcoinPreprocessor()
        
        x_price = self.preprocessor.preprocess_for_inference(
            prices, window_size, input_stats
        )
        
        return self.predict_with_uncertainty(x_price, n_samples)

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