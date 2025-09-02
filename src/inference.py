import torch
import numpy as np
from typing import Tuple, Dict, Any, Optional, List
import time
import threading
import logging

logger = logging.getLogger(__name__)


class BNNInference:
    def __init__(self, model, device="cpu", num_samples=20):
        self.model = model
        self.device = device
        self.num_samples = num_samples
        self.model.to(device)
        self.model.eval()
        self._inference_lock = threading.Lock()

        if hasattr(model, "config"):
            self.config = model.config
        else:
            self.config = {"volatility_window": 60}

    @classmethod
    def from_checkpoint(cls, checkpoint_path: str, device="cpu", num_samples=20):
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )

        from .models import BNN

        likelihood = checkpoint.get("likelihood", "gaussian")

        model = BNN(
            window_size=checkpoint["window_size"],
            bnn_sizes=checkpoint["bnn_sizes"],
            likelihood=likelihood,
            prior_std=checkpoint.get("prior_std", 1.0),
        )

        model.load_state_dict(checkpoint["model_state_dict"])

        if "config" in checkpoint:
            model.config = checkpoint["config"]

        return cls(model, device, num_samples)

    def validate_input(
        self, price_data: np.ndarray, volatility_data: np.ndarray
    ) -> bool:
        if len(price_data) != len(volatility_data):
            raise ValueError("Price and volatility data must have same length")
        if len(price_data) < self.model.window_size:
            raise ValueError(
                f"Need at least {self.model.window_size} data points, got {len(price_data)}"
            )
        if np.isnan(price_data).any() or np.isnan(volatility_data).any():
            raise ValueError("Input data contains NaN values")
        if np.isinf(price_data).any() or np.isinf(volatility_data).any():
            raise ValueError("Input data contains infinite values")
        return True

    def preprocess(
        self,
        price_data: np.ndarray,
        volatility_data: np.ndarray,
        price_stats: Tuple[float, float],
        volatility_stats: Tuple[float, float],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        from .preprocessing import BitcoinPreprocessor

        volatility_window = self.config.get("volatility_window", 60)
        preprocessor = BitcoinPreprocessor(volatility_window=volatility_window)

        input_stats = (
            price_stats[0],
            price_stats[1],
            volatility_stats[0],
            volatility_stats[1],
        )

        x_price, x_volatility = preprocessor.preprocess_for_inference(
            price_data, self.model.window_size, input_stats
        )

        return x_price.to(self.device), x_volatility.to(self.device)

    def predict_single(
        self, x_price: torch.Tensor, x_volatility: torch.Tensor
    ) -> Dict[str, float]:
        start_time = time.time()

        with torch.no_grad():
            outputs = self.model(x_price, x_volatility, sample=False)

        inference_time = time.time() - start_time

        return {
            "prediction": float(outputs["mean"].cpu().item()),
            "inference_time_ms": inference_time * 1000,
        }

    def predict_with_uncertainty(
        self, x_price: torch.Tensor, x_volatility: torch.Tensor
    ) -> Dict[str, Any]:
        start_time = time.time()

        with self._inference_lock:
            was_training = self.model.training

            try:
                self.model.train()

                from .utils import sample_predictions

                predictions_dict = sample_predictions(
                    self.model,
                    x_price,
                    x_volatility,
                    self.num_samples,
                    return_samples=False,
                )

            finally:
                self.model.train(was_training)

        mean_pred = float(predictions_dict["mean"].cpu().item())
        total_std_pred = float(predictions_dict["total_std"].cpu().item())
        confidence_interval = (
            float(predictions_dict["pred_interval_95"]["lower"].cpu().item()),
            float(predictions_dict["pred_interval_95"]["upper"].cpu().item()),
        )

        inference_time = time.time() - start_time

        return {
            "mean_prediction": mean_pred,
            "total_std_prediction": total_std_pred,
            "confidence_interval_95": confidence_interval,
            "epistemic_uncertainty": float(
                predictions_dict["epistemic_var"].sqrt().cpu().item()
            ),
            "aleatoric_uncertainty": float(
                predictions_dict["aleatoric_var"].sqrt().cpu().item()
            ),
            "num_samples": self.num_samples,
            "inference_time_ms": inference_time * 1000,
        }

    def predict(
        self,
        price_data: np.ndarray,
        volatility_data: np.ndarray,
        price_stats: Tuple[float, float],
        volatility_stats: Tuple[float, float],
        with_uncertainty: bool = False,
    ) -> Dict[str, Any]:

        self.validate_input(price_data, volatility_data)
        x_price, x_volatility = self.preprocess(
            price_data, volatility_data, price_stats, volatility_stats
        )

        if with_uncertainty:
            result = self.predict_with_uncertainty(x_price, x_volatility)
        else:
            result = self.predict_single(x_price, x_volatility)

        result["model_info"] = {
            "window_size": self.model.window_size,
            "device": str(self.device),
            "parameters": sum(p.numel() for p in self.model.parameters()),
        }

        result["model_info"]["volatility_window"] = self.config.get(
            "volatility_window", 60
        )

        return result

    def batch_predict(
        self,
        data_sequences: List[Tuple[np.ndarray, np.ndarray]],
        price_stats: Tuple[float, float],
        volatility_stats: Tuple[float, float],
        with_uncertainty: bool = False,
    ) -> list:
        results = []

        for price_data, volatility_data in data_sequences:
            try:
                result = self.predict(
                    price_data,
                    volatility_data,
                    price_stats,
                    volatility_stats,
                    with_uncertainty,
                )
                result["status"] = "success"
            except Exception as e:
                result = {"status": "error", "error": str(e)}

            results.append(result)

        return results

    def to_torchscript(
        self, example_inputs: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    ):
        if example_inputs is None:
            x_price = torch.randn(1, self.model.window_size, device=self.device)
            x_volatility = torch.randn(1, self.model.window_size, device=self.device)
        else:
            x_price, x_volatility = example_inputs

        self.model.eval()
        traced_model = torch.jit.trace(
            self.model, (x_price, x_volatility), strict=False
        )
        return traced_model
