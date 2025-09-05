import numpy as np
import torch
from .utils import sample_predictions
import time
import threading


class BNNInference:
    def __init__(
        self,
        model,
        input_stats,
        target_stats,
        price_stats,
        volatility_stats,
        device='mps',
        num_samples=20,
        config=None,
    ):
        self.model = model.to(device)
        self.input_stats = input_stats
        self.target_stats = target_stats
        self.price_stats = price_stats
        self.volatility_stats = volatility_stats
        self.device = device
        self.num_samples = num_samples
        self.config = config or {}
        self._inference_lock = threading.Lock()


    def _prepare_inputs(
        self,
        price_data,
        volatility_data,
        price_stats,
        volatility_stats,
    ):
        if len(price_data) != len(volatility_data):
            raise ValueError("price_data and volatility_data must have the same length")

        x_price = torch.tensor(price_data, dtype=torch.float32, device=self.device)
        x_volatility = torch.tensor(
            volatility_data, dtype=torch.float32, device=self.device
        )

        if x_price.dim() == 1:
            x_price = x_price.unsqueeze(0)
        if x_volatility.dim() == 1:
            x_volatility = x_volatility.unsqueeze(0)

        if price_stats:
            price_median, price_iqr = price_stats
            x_price = (x_price - price_median) / price_iqr

        if volatility_stats:
            vol_median, vol_iqr = volatility_stats
            x_volatility = (x_volatility - vol_median) / vol_iqr

        return x_price, x_volatility


    def predict_single(
        self, x_price, x_volatility
    ):
        start_time = time.time()

        with self._inference_lock:
            outputs = self.model(x_price, x_volatility, sample=False)

        inference_time = time.time() - start_time

        return {
            "prediction": outputs["mean"].cpu().item(),
            "inference_time_ms": inference_time * 1000,
        }


    def predict_with_uncertainty(
        self, x_price, x_volatility
    ):
        start_time = time.time()

        with self._inference_lock:
            predictions_dict = sample_predictions(
                self.model, x_price, x_volatility, n_samples=self.num_samples
            )

        mean_pred = predictions_dict["mean"].cpu().item()
        total_std_pred = predictions_dict["total_std"].cpu().item()

        confidence_interval = (
            predictions_dict["pred_interval_95"]["lower"].cpu().item(),
            predictions_dict["pred_interval_95"]["upper"].cpu().item(),
        )

        inference_time = time.time() - start_time

        return {
            "mean_prediction": mean_pred,
            "total_std_prediction": total_std_pred,
            "confidence_interval_95": confidence_interval,
            "epistemic_uncertainty": predictions_dict["epistemic_var"].sqrt().cpu().item(),
            "aleatoric_uncertainty": predictions_dict["aleatoric_var"].sqrt().cpu().item(),
            "num_samples": self.num_samples,
            "inference_time_ms": inference_time * 1000,
        }


    def predict(
        self,
        price_data,
        volatility_data,
        price_stats,
        volatility_stats,
        with_uncertainty=False,
    ):
        x_price, x_volatility = self._prepare_inputs(
            price_data, volatility_data, price_stats, volatility_stats
        )

        if with_uncertainty:
            result = self.predict_with_uncertainty(x_price, x_volatility)
        else:
            result = self.predict_single(x_price, x_volatility)

        result["model_info"] = {
            "window_size": self.model.window_size,
            "device": self.device,
            "parameters": sum(p.numel() for p in self.model.parameters()),
        }

        result["model_info"]["volatility_window"] = self.config.get(
            "volatility_window", 60
        )

        return result


    def batch_predict(
        self,
        data_sequences,
        price_stats,
        volatility_stats,
        with_uncertainty=False,
    ):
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
        self, example_inputs = None
    ):
        if example_inputs is None:
            example_inputs = (
                torch.randn(1, self.model.window_size, device=self.device),
                torch.randn(1, self.model.window_size, device=self.device),
            )

        traced_model = torch.jit.trace(self.model, example_inputs)
        return traced_model
