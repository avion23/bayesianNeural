"""Strict schema-7 checkpoints and deterministic Gaussian prediction."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import RunConfig
from .data import FEATURE_NAMES, MarketSeries, Normalizer, latest_window
from .model import BayesianReturnModel, ModelOutput
from .probability import normal_quantile
from .training import TrainingResult, build_model

SCHEMA_VERSION = 7
MODEL_TYPE = "diagonal_pfp_gaussian_bnn"
_CHECKPOINT_KEYS = {
    "schema_version",
    "model_type",
    "feature_names",
    "config",
    "normalizer",
    "expected_interval_ns",
    "model_state_dict",
    "summary",
    "history",
}


def save_checkpoint(path: str | Path, result: TrainingResult) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    payload = {
        "schema_version": SCHEMA_VERSION,
        "model_type": MODEL_TYPE,
        "feature_names": list(FEATURE_NAMES),
        "config": result.config.to_dict(),
        "normalizer": result.data.normalizer.to_dict(),
        "expected_interval_ns": result.data.expected_interval_ns,
        "model_state_dict": result.model.state_dict(),
        "summary": result.summary(),
        "history": list(result.history),
    }
    torch.save(payload, temporary)
    os.replace(temporary, destination)


def load_checkpoint_payload(path: str | Path) -> dict[str, Any]:
    """Load and validate only the new model schema; old artifacts fail closed."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or set(payload) != _CHECKPOINT_KEYS:
        raise ValueError("checkpoint keys do not match the strict schema")
    if payload["schema_version"] != SCHEMA_VERSION:
        raise ValueError(
            f"checkpoint schema {payload['schema_version']} is incompatible; "
            f"expected {SCHEMA_VERSION}"
        )
    if payload["model_type"] != MODEL_TYPE:
        raise ValueError("checkpoint model_type is incompatible")
    if tuple(payload["feature_names"]) != FEATURE_NAMES:
        raise ValueError("checkpoint feature contract is incompatible")
    RunConfig.from_dict(payload["config"])
    Normalizer.from_dict(payload["normalizer"])
    if int(payload["expected_interval_ns"]) <= 0:
        raise ValueError("checkpoint interval is invalid")
    if not isinstance(payload["model_state_dict"], dict):
        raise ValueError("checkpoint state dictionary is invalid")
    if not isinstance(payload["history"], list) or not isinstance(
        payload["summary"], dict
    ):
        raise ValueError("checkpoint report fields are invalid")
    return payload


@dataclass(slots=True)
class BayesianPredictor:
    model: BayesianReturnModel
    config: RunConfig
    normalizer: Normalizer
    expected_interval_ns: int
    device: torch.device

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "BayesianPredictor":
        payload = load_checkpoint_payload(path)
        config = RunConfig.from_dict(payload["config"])
        model = build_model(config)
        model.load_state_dict(payload["model_state_dict"], strict=True)
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        target_device = torch.device(device)
        if target_device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable")
        model.to(target_device).eval()
        model.validate()
        return cls(
            model=model,
            config=config,
            normalizer=Normalizer.from_dict(payload["normalizer"]),
            expected_interval_ns=int(payload["expected_interval_ns"]),
            device=target_device,
        )

    def _tensor(self, normalized_window: np.ndarray) -> torch.Tensor:
        value = np.asarray(normalized_window, dtype=np.float32)
        expected = (self.config.window_size, len(FEATURE_NAMES))
        if value.shape != expected:
            raise ValueError(
                f"expected normalized window {expected}, got {value.shape}"
            )
        return torch.from_numpy(value).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def predict_normalized(self, normalized_window: np.ndarray) -> ModelOutput:
        return self.model.predict(self._tensor(normalized_window))

    @torch.no_grad()
    def predict_market(self, market: MarketSeries) -> dict[str, float]:
        window = latest_window(market, self.config, self.expected_interval_ns)
        output = self.predict_normalized(self.normalizer.normalize_inputs(window))
        scale = self.normalizer.target_scale
        mean = float(output.mean[0]) * scale
        aleatoric = float(output.aleatoric_variance[0]) * scale**2
        epistemic = float(output.epistemic_variance[0]) * scale**2
        total = float(output.total_variance[0]) * scale**2
        standard_deviation = total**0.5
        probability_up = float(
            0.5
            * (1.0 + torch.erf(torch.tensor(mean / standard_deviation / np.sqrt(2.0))))
        )
        q80 = normal_quantile(0.90)
        q95 = normal_quantile(0.975)
        return {
            "mean": mean,
            "location": mean,
            "aleatoric_variance": aleatoric,
            "epistemic_variance": epistemic,
            "total_variance": total,
            "total_std": standard_deviation,
            "probability_up": probability_up,
            "probability_down": 1.0 - probability_up,
            "interval_80_lower": mean - q80 * standard_deviation,
            "interval_80_upper": mean + q80 * standard_deviation,
            "interval_95_lower": mean - q95 * standard_deviation,
            "interval_95_upper": mean + q95 * standard_deviation,
        }
