"""Strict checkpoint schema and one-pass raw-market inference."""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import RunConfig
from .data import FEATURE_NAMES, MarketSeries, Normalizer, latest_window
from .model import BayesianReturnModel
from .probability import probability_positive, student_t_quantile
from .training import TrainingResult, build_model


CHECKPOINT_SCHEMA = 1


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
    aleatoric_std_uncalibrated: float
    epistemic_std_uncalibrated: float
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
            "aleatoric_std_uncalibrated": self.aleatoric_std_uncalibrated,
            "epistemic_std_uncalibrated": self.epistemic_std_uncalibrated,
            "degrees_of_freedom": self.degrees_of_freedom,
        }


@dataclass(frozen=True, slots=True)
class LoadedCheckpoint:
    model: BayesianReturnModel
    config: RunConfig
    normalizer: Normalizer
    calibration_scale: float
    expected_interval_ns: int
    metrics: dict[str, Any]

    @torch.no_grad()
    def predict(self, market: MarketSeries) -> Prediction:
        window = latest_window(
            market, self.config, self.expected_interval_ns
        )
        normalized = self.normalizer.normalize_inputs(window)
        inputs = torch.from_numpy(normalized).unsqueeze(0)
        output = self.model.predict(inputs)

        target_scale = self.normalizer.target_scale
        location = float(output.location[0]) * target_scale
        predictive_scale = (
            float(output.predictive_scale[0])
            * self.calibration_scale
            * target_scale
        )
        total_std = (
            float(torch.sqrt(output.total_variance[0]))
            * self.calibration_scale
            * target_scale
        )
        probability_up = float(
            probability_positive(
                torch.tensor(location),
                torch.tensor(predictive_scale),
                float(output.degrees_of_freedom),
            )
        )
        probability_down = 1.0 - probability_up
        df = float(output.degrees_of_freedom)
        quantile_80 = student_t_quantile(0.90, df)
        quantile_95 = student_t_quantile(0.975, df)
        half_width_80 = quantile_80 * predictive_scale
        half_width_95 = quantile_95 * predictive_scale
        return Prediction(
            horizon_bars=self.config.horizon,
            location=location,
            total_std=total_std,
            predictive_scale=predictive_scale,
            probability_up=probability_up,
            probability_down=probability_down,
            interval_80_lower=location - half_width_80,
            interval_80_upper=location + half_width_80,
            interval_95_lower=location - half_width_95,
            interval_95_upper=location + half_width_95,
            aleatoric_std_uncalibrated=(
                float(torch.sqrt(output.aleatoric_variance[0])) * target_scale
            ),
            epistemic_std_uncalibrated=(
                float(torch.sqrt(output.location_variance[0])) * target_scale
            ),
            degrees_of_freedom=df,
        )


def _payload(result: TrainingResult) -> dict[str, Any]:
    return {
        "schema": CHECKPOINT_SCHEMA,
        "feature_names": list(FEATURE_NAMES),
        "config": result.config.to_dict(),
        "normalizer": result.data.normalizer.to_dict(),
        "calibration_scale": result.calibration_scale,
        "expected_interval_ns": result.data.expected_interval_ns,
        "model_state": result.model.state_dict(),
        "summary": result.summary(),
        "history": list(result.history),
    }


def save_checkpoint(path: str | Path, result: TrainingResult) -> None:
    """Atomically save one complete, strict-schema checkpoint."""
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
        "calibration_scale",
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
    calibration_scale = float(payload["calibration_scale"])
    expected_interval_ns = int(payload["expected_interval_ns"])
    if calibration_scale <= 0.0:
        raise ValueError("checkpoint calibration_scale must be positive")
    if expected_interval_ns <= 0:
        raise ValueError("checkpoint expected_interval_ns must be positive")

    model = build_model(config).to(device)
    model.load_state_dict(payload["model_state"], strict=True)
    model.eval()
    return LoadedCheckpoint(
        model=model,
        config=config,
        normalizer=normalizer,
        calibration_scale=calibration_scale,
        expected_interval_ns=expected_interval_ns,
        metrics=dict(payload["summary"]),
    )
