"""Strict checkpoint schema and deterministic online inference."""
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
from .probability import (
    dynamic_update,
    probability_positive,
    student_t_quantile,
)
from .training import TrainingResult, build_model

SCHEMA_VERSION = 6
MODEL_TYPE = "rich_dynamic_beta_gamma_normal_inverse_gamma_bnn"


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
        "state_timestamp_ns": int(result.data.test.end_time_ns[-1]),
        "model_state_dict": result.model.state_dict(),
        "summary": result.summary(),
        "history": list(result.history),
    }
    torch.save(payload, temporary)
    os.replace(temporary, destination)


def load_checkpoint_payload(path: str | Path) -> dict[str, Any]:
    # The schema contains tensors and primitive containers only. weights_only
    # prevents arbitrary pickle globals from executing during load.
    payload = torch.load(path, map_location="cpu", weights_only=True)
    required = {
        "schema_version",
        "model_type",
        "feature_names",
        "config",
        "normalizer",
        "expected_interval_ns",
        "state_timestamp_ns",
        "model_state_dict",
        "summary",
        "history",
    }
    if not isinstance(payload, dict) or set(payload) != required:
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
    if int(payload["expected_interval_ns"]) <= 0:
        raise ValueError("checkpoint interval is invalid")
    if int(payload["state_timestamp_ns"]) <= 0:
        raise ValueError("checkpoint state timestamp is invalid")
    if not isinstance(payload["model_state_dict"], dict):
        raise ValueError("checkpoint state dictionary is invalid")
    return payload


@dataclass(slots=True)
class BayesianPredictor:
    model: BayesianReturnModel
    config: RunConfig
    normalizer: Normalizer
    expected_interval_ns: int
    state_timestamp_ns: int
    device: torch.device

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "BayesianPredictor":
        payload = load_checkpoint_payload(path)
        config = RunConfig.from_dict(payload["config"])
        model = build_model(config)
        model.load_state_dict(payload["model_state_dict"], strict=True)
        target_device = torch.device(device)
        if target_device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable")
        model.to(target_device).eval()
        model.validate_conditioned_state(
            require_rich=config.rich_enabled and config.rich_strength > 0.0
        )
        return cls(
            model=model,
            config=config,
            normalizer=Normalizer.from_dict(payload["normalizer"]),
            expected_interval_ns=int(payload["expected_interval_ns"]),
            state_timestamp_ns=int(payload["state_timestamp_ns"]),
            device=target_device,
        )

    @property
    def horizon_ns(self) -> int:
        return self.expected_interval_ns * self.config.horizon

    def transition_for_timestamp(self, timestamp_ns: int) -> float:
        elapsed = int(timestamp_ns) - self.state_timestamp_ns
        if elapsed < 0:
            raise ValueError("prediction timestamp precedes the Bayesian state")
        return elapsed / float(self.horizon_ns)

    def _tensor(self, normalized_window: np.ndarray) -> torch.Tensor:
        value = np.asarray(normalized_window, dtype=np.float32)
        expected = (self.config.window_size, len(FEATURE_NAMES))
        if value.shape != expected:
            raise ValueError(
                f"expected normalized window {expected}, got {value.shape}"
            )
        return torch.from_numpy(value).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def predict_normalized(
        self,
        normalized_window: np.ndarray,
        *,
        transition_steps: float = 1.0,
    ) -> ModelOutput:
        transition = torch.tensor(
            [transition_steps],
            dtype=torch.float64,
            device=self.device,
        )
        return self.model.predict(self._tensor(normalized_window), transition)

    @torch.no_grad()
    def predict_market(
        self,
        market: MarketSeries,
        *,
        transition_steps: float | None = None,
    ) -> dict[str, float]:
        window = latest_window(
            market,
            self.config,
            self.expected_interval_ns,
        )
        normalized = self.normalizer.normalize_inputs(window)
        if transition_steps is None:
            transition_steps = self.transition_for_timestamp(
                int(market.timestamp_ns[-1])
            )
        output = self.predict_normalized(
            normalized,
            transition_steps=transition_steps,
        )
        target_scale = self.normalizer.target_scale
        location = output.location[0] * target_scale
        predictive_scale = output.predictive_scale[0] * target_scale
        df = output.degrees_of_freedom[0]
        probability_up = probability_positive(location, predictive_scale, df)
        q80 = student_t_quantile(0.90, float(df))
        q95 = student_t_quantile(0.975, float(df))
        return {
            "location": float(location),
            "predictive_scale": float(predictive_scale),
            "total_std": float(output.total_std[0]) * target_scale,
            "epistemic_std": float(torch.sqrt(output.epistemic_variance[0]))
            * target_scale,
            "aleatoric_std": float(torch.sqrt(output.aleatoric_variance[0]))
            * target_scale,
            "degrees_of_freedom": float(df),
            "probability_up": float(probability_up),
            "probability_down": float(1.0 - probability_up),
            "interval_80_lower": float(location - q80 * predictive_scale),
            "interval_80_upper": float(location + q80 * predictive_scale),
            "interval_95_lower": float(location - q95 * predictive_scale),
            "interval_95_upper": float(location + q95 * predictive_scale),
            "leverage": float(output.leverage[0]),
            "transition_steps": float(transition_steps),
        }

    @torch.no_grad()
    def update_normalized(
        self,
        normalized_window: np.ndarray,
        normalized_target: float,
        *,
        transition_steps: float = 1.0,
        state_timestamp_ns: int | None = None,
    ) -> None:
        if transition_steps < 0.0:
            raise ValueError("transition_steps must be non-negative")
        if state_timestamp_ns is None:
            next_timestamp = self.state_timestamp_ns + int(
                round(transition_steps * self.horizon_ns)
            )
        else:
            next_timestamp = int(state_timestamp_ns)
            if next_timestamp < self.state_timestamp_ns:
                raise ValueError("state timestamp cannot move backwards")
        inputs = self._tensor(normalized_window)
        design, relative_std, _, _ = self.model.design_and_noise(inputs)
        _, state = dynamic_update(
            design[0],
            relative_std[0],
            torch.tensor(
                normalized_target,
                dtype=torch.float64,
                device=self.device,
            ),
            self.model.dynamic_state(),
            self.model.process_variance().double(),
            self.config.covariance_jitter,
            transition_steps,
            self.model.variance_discount().double(),
        )
        self.model.set_dynamic_state(state)
        self.state_timestamp_ns = next_timestamp

    def update_raw(
        self,
        normalized_window: np.ndarray,
        raw_target: float,
        *,
        transition_steps: float = 1.0,
        state_timestamp_ns: int | None = None,
    ) -> None:
        self.update_normalized(
            normalized_window,
            raw_target / self.normalizer.target_scale,
            transition_steps=transition_steps,
            state_timestamp_ns=state_timestamp_ns,
        )
