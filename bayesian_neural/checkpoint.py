"""Schema-7 checkpoints and deterministic Gaussian prediction."""

from __future__ import annotations

import math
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
from .training import TrainingResult, build_model, resolve_device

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


def _feature_names_for_config(config: RunConfig) -> list[str]:
    names = list(FEATURE_NAMES)
    if config.rv_horizons or config.gk_horizons or config.semivariance_horizons:
        names.extend(f"log_rv_{horizon}" for horizon in config.rv_horizons)
        names.extend(f"log_gk_{horizon}" for horizon in config.gk_horizons)
        names.extend(f"log_semivar_{horizon}" for horizon in config.semivariance_horizons)
    elif config.resolved_input_features > len(names):
        for idx in range(len(names), config.resolved_input_features):
            names.append(f"extra_feature_{idx}")
    return names


def save_checkpoint(path: str | Path, result: TrainingResult) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    payload = {
        "schema_version": SCHEMA_VERSION,
        "model_type": MODEL_TYPE,
        "feature_names": _feature_names_for_config(result.config),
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
    """Load and validate checkpoint schema; incompatible versions fail closed."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not _CHECKPOINT_KEYS.issubset(payload):
        raise ValueError("checkpoint keys do not match the schema")
    if payload["schema_version"] != SCHEMA_VERSION:
        raise ValueError(
            f"checkpoint schema {payload['schema_version']} is incompatible; "
            f"expected {SCHEMA_VERSION}"
        )
    if payload["model_type"] != MODEL_TYPE:
        raise ValueError("checkpoint model_type is incompatible")
    config = RunConfig.from_dict(payload["config"])
    expected_names = _feature_names_for_config(config)
    saved_names = list(payload["feature_names"])
    if saved_names != expected_names and not (
        config.resolved_input_features == len(FEATURE_NAMES)
        and saved_names == list(FEATURE_NAMES)
    ):
        raise ValueError("checkpoint feature contract is incompatible")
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


def _extract_concept_buffers(
    state_dict: dict[str, torch.Tensor],
) -> tuple[dict[int, torch.Tensor] | None, dict[int, torch.Tensor] | None]:
    priors: dict[int, torch.Tensor] = {}
    stds: dict[int, torch.Tensor] = {}
    prefix = "bnn_layers."
    for key, tensor in state_dict.items():
        if not key.startswith(prefix):
            continue
        parts = key.split(".")
        if len(parts) != 3 or not parts[1].isdigit():
            continue
        layer_idx = int(parts[1])
        if parts[2] == "weight_prior_mean":
            priors[layer_idx] = tensor
        elif parts[2] == "weight_prior_std_map":
            stds[layer_idx] = tensor
    return (priors or None), (stds or None)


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
        state_dict = payload["model_state_dict"]
        concept_priors, concept_stds = _extract_concept_buffers(state_dict)
        model = build_model(
            config,
            concept_priors=concept_priors,
            concept_prior_stds=concept_stds,
        )
        model.load_state_dict(state_dict, strict=True)
        target_device = resolve_device(device)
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
        expected = (self.config.window_size, self.config.resolved_input_features)
        if value.shape != expected:
            raise ValueError(
                f"expected normalized window {expected}, got {value.shape}"
            )
        return torch.from_numpy(value).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def predict_normalized(self, normalized_window: np.ndarray) -> ModelOutput:
        return self.model.predict(self._tensor(normalized_window))

    @torch.no_grad()
    def predict_market(self, market: MarketSeries) -> dict[str, float | None]:
        window = latest_window(market, self.config, self.expected_interval_ns)
        output = self.predict_normalized(self.normalizer.normalize_inputs(window))
        scale = self.normalizer.target_scale
        mean = float(self.normalizer.denormalize_targets(float(output.mean[0])))
        aleatoric = float(output.aleatoric_variance[0]) * scale**2
        epistemic = float(output.epistemic_variance[0]) * scale**2
        total = float(output.total_variance[0]) * scale**2
        standard_deviation = total**0.5
        q80 = normal_quantile(0.90)
        q95 = normal_quantile(0.975)

        result: dict[str, float | None] = {
            "mean": mean,
            "location": mean,
            "aleatoric_variance": aleatoric,
            "epistemic_variance": epistemic,
            "total_variance": total,
            "total_std": standard_deviation,
            "interval_80_lower": mean - q80 * standard_deviation,
            "interval_80_upper": mean + q80 * standard_deviation,
            "interval_95_lower": mean - q95 * standard_deviation,
            "interval_95_upper": mean + q95 * standard_deviation,
        }
        if self.config.target_mode == "log_realized_volatility":
            # Total-horizon return volatility sigma_H = sqrt(H * exp(log_rv))
            # and posterior log-sigma std (0.5 * std of log_rv) for fair_value.
            result["predicted_volatility"] = math.sqrt(
                float(self.config.horizon)
            ) * math.exp(0.5 * mean)
            result["log_sigma_std"] = 0.5 * standard_deviation
            result["probability_up"] = None
            result["probability_down"] = None
        else:
            probability_up = float(
                0.5
                * (
                    1.0
                    + math.erf(mean / max(standard_deviation, 1e-12) / math.sqrt(2.0))
                )
            )
            result["probability_up"] = probability_up
            result["probability_down"] = 1.0 - probability_up
        return result
