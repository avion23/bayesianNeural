"""Strict checkpoint schema and one-pass raw-market inference."""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .config import RunConfig
from .data import FEATURE_NAMES, MarketSeries, Normalizer, latest_window
from .model import BayesianReturnModel
from .probability import (
    probability_positive,
    student_t_quantile,
)
from .training import TrainingResult, build_model


CHECKPOINT_SCHEMA = 3


@dataclass(frozen=True, slots=True)
class Prediction:
    horizon_bars: int
    location: float
    total_std: float
    predictive_scale: float
    probability_up: float
    probability_down: float
    interval_80_lower: float
    interval_80_upper: float
    interval_95_lower: float
    interval_95_upper: float
    aleatoric_std: float
    epistemic_std: float
    degrees_of_freedom: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "horizon_bars": self.horizon_bars,
            "location": self.location,
            "total_std": self.total_std,
            "predictive_scale": self.predictive_scale,
            "probability_up": self.probability_up,
            "probability_down": self.probability_down,
            "interval_80": {
                "lower": self.interval_80_lower,
                "upper": self.interval_80_upper,
            },
            "interval_95": {
                "lower": self.interval_95_lower,
                "upper": self.interval_95_upper,
            },
            "aleatoric_std": self.aleatoric_std,
            "epistemic_std": self.epistemic_std,
            "degrees_of_freedom": self.degrees_of_freedom,
        }


@dataclass(frozen=True, slots=True)
class LoadedCheckpoint:
    model: BayesianReturnModel
    config: RunConfig
    normalizer: Normalizer
    expected_interval_ns: int
    metrics: dict[str, Any]

    @torch.no_grad()
    def predict(self, market: MarketSeries) -> Prediction:
        window = latest_window(
            market,
            self.config,
            self.expected_interval_ns,
        )
        normalized = self.normalizer.normalize_inputs(window)
        output = self.model.predict(torch.from_numpy(normalized).unsqueeze(0))
        target_scale = self.normalizer.target_scale
        location = float(output.location[0]) * target_scale
        predictive_scale = float(output.predictive_scale[0]) * target_scale
        total_std = float(output.total_std[0]) * target_scale
        degrees_of_freedom = float(output.degrees_of_freedom)
        probability_up = float(
            probability_positive(
                torch.tensor(location),
                torch.tensor(predictive_scale),
                degrees_of_freedom,
            )
        )
        q80 = student_t_quantile(0.90, degrees_of_freedom)
        q95 = student_t_quantile(0.975, degrees_of_freedom)
        return Prediction(
            horizon_bars=self.config.horizon,
            location=location,
            total_std=total_std,
            predictive_scale=predictive_scale,
            probability_up=probability_up,
            probability_down=1.0 - probability_up,
            interval_80_lower=location - q80 * predictive_scale,
            interval_80_upper=location + q80 * predictive_scale,
            interval_95_lower=location - q95 * predictive_scale,
            interval_95_upper=location + q95 * predictive_scale,
            aleatoric_std=(
                float(torch.sqrt(output.aleatoric_variance[0])) * target_scale
            ),
            epistemic_std=(
                float(torch.sqrt(output.epistemic_variance[0])) * target_scale
            ),
            degrees_of_freedom=degrees_of_freedom,
        )


def _payload(result: TrainingResult) -> dict[str, Any]:
    return {
        "schema": CHECKPOINT_SCHEMA,
        "feature_names": list(FEATURE_NAMES),
        "config": result.config.to_dict(),
        "normalizer": result.data.normalizer.to_dict(),
        "expected_interval_ns": result.data.expected_interval_ns,
        "model_state": result.model.state_dict(),
        "summary": result.summary(),
        "history": list(result.history),
    }


def save_checkpoint(path: str | Path, result: TrainingResult) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=destination.name + ".",
        suffix=".tmp",
        dir=destination.parent,
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        torch.save(_payload(result), temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> LoadedCheckpoint:
    payload = torch.load(path, map_location=device, weights_only=False)
    required = {
        "schema",
        "feature_names",
        "config",
        "normalizer",
        "expected_interval_ns",
        "model_state",
        "summary",
        "history",
    }
    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError("checkpoint keys do not match the canonical schema")
    if int(payload["schema"]) != CHECKPOINT_SCHEMA:
        raise ValueError(
            f"unsupported checkpoint schema {payload['schema']}; "
            f"expected {CHECKPOINT_SCHEMA}"
        )
    if tuple(payload["feature_names"]) != FEATURE_NAMES:
        raise ValueError("checkpoint feature contract does not match this build")

    config = RunConfig.from_dict(payload["config"])
    normalizer = Normalizer.from_dict(payload["normalizer"])
    expected_interval_ns = int(payload["expected_interval_ns"])
    if expected_interval_ns <= 0:
        raise ValueError("checkpoint expected_interval_ns must be positive")

    model = build_model(config).to(device)
    model.load_state_dict(payload["model_state"], strict=True)
    if not bool(model.posterior_fitted):
        raise ValueError("checkpoint does not contain a conditioned posterior")
    model.eval()
    return LoadedCheckpoint(
        model=model,
        config=config,
        normalizer=normalizer,
        expected_interval_ns=expected_interval_ns,
        metrics=dict(payload["summary"]),
    )
