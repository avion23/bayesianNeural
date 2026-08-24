"""Canonical sampling-free Bayesian return model.

The feature extractor and conditional scale head are deterministic. Only the
return-location head has a Gaussian weight posterior. This is a Bayesian neural
linear model: posterior predictive location moments are exact conditional on
the learned features, and inference is one deterministic forward pass.
"""
from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn as nn

from .canonical_bnn import (
    EPS_VARIANCE,
    LOG_VARIANCE_MAX,
    LOG_VARIANCE_MIN,
    LOG_VARIANCE_RANGE,
    NPNActivation,
    VariationalLayer,
    raw_variance_to_log_var,
    student_t_direction_probability,
    student_t_moment_match,
)
from .student_t_math import student_t_quantile

MODEL_TYPE = "bayesian_last_layer"
MODEL_SCHEMA_VERSION = 3

_ACTIVATIONS: dict[str, Callable[[], nn.Module]] = {
    "npn": NPNActivation,
    "relu": nn.ReLU,
    "silu": nn.SiLU,
    "tanh": nn.Tanh,
}


def supported_activations() -> tuple[str, ...]:
    return tuple(sorted(_ACTIVATIONS))


def _make_activation(name: str) -> nn.Module:
    try:
        return _ACTIVATIONS[name]()
    except KeyError as error:
        choices = ", ".join(supported_activations())
        raise ValueError(
            f"unsupported activation {name!r}; choose one of: {choices}"
        ) from error


def _inverse_softplus(value: float) -> float:
    if value <= 0.0:
        raise ValueError("inverse softplus input must be positive")
    return math.log(math.expm1(value))


class BayesianReturnModel(nn.Module):
    """Deterministic MLP plus one analytical Bayesian location head.

    ``bnn_sizes`` keeps the historical constructor shape: all entries except
    the final ``2`` are deterministic hidden widths. The two logical outputs
    are location and conditional variance; only location weights are Bayesian.
    """

    model_type = MODEL_TYPE
    schema_version = MODEL_SCHEMA_VERSION

    def __init__(
        self,
        window_size: int,
        bnn_sizes: list[int] | tuple[int, ...] | None = None,
        prior_std: float = 0.1,
        likelihood: str = "gaussian",
        num_features: int = 5,
        activation: str = "silu",
        rho_init: float = -2.0,
        horizon_steps: float = 1.0,
        horizon_variance_steps: float | None = None,
        student_t_df: float = 4.0,
        predict_mu: bool = True,
    ) -> None:
        super().__init__()
        if window_size <= 0 or num_features <= 0:
            raise ValueError("window_size and num_features must be positive")
        if likelihood != "gaussian":
            raise ValueError("BayesianReturnModel requires a positive scale head")
        if not predict_mu:
            raise ValueError("BayesianReturnModel requires predict_mu=True")
        if prior_std <= 0.0:
            raise ValueError("prior_std must be positive")
        if student_t_df <= 2.0001:
            raise ValueError("student_t_df must be greater than 2.0001")
        if horizon_steps <= 0.0:
            raise ValueError("horizon_steps must be positive")

        sizes = list(bnn_sizes or [128, 64, 2])
        if not sizes or sizes[-1] != 2:
            raise ValueError("bnn_sizes must end in 2: location and scale")
        hidden_sizes = sizes[:-1]
        if any(width <= 0 for width in hidden_sizes):
            raise ValueError("hidden widths must be positive")

        variance_steps = (
            float(horizon_steps)
            if horizon_variance_steps is None
            else float(horizon_variance_steps)
        )
        if variance_steps <= 0.0:
            raise ValueError("horizon_variance_steps must be positive")

        self.window_size = int(window_size)
        self.num_features = int(num_features)
        self.likelihood = likelihood
        self.activation_name = activation

        widths = [self.window_size * self.num_features, *hidden_sizes]
        modules: list[nn.Module] = []
        for input_width, output_width in zip(widths, widths[1:]):
            modules.append(nn.Linear(input_width, output_width))
            modules.append(_make_activation(activation))
        self.backbone = nn.Sequential(*modules)
        feature_width = widths[-1]
        # Fix the feature scale seen by the Bayesian prior. Without this, a
        # point-estimated backbone can inflate h and shrink w, evading the KL.
        self.feature_norm = nn.LayerNorm(
            feature_width, elementwise_affine=False
        )

        self.location_head = VariationalLayer(
            feature_width,
            1,
            prior_std=prior_std,
            rho_init=rho_init,
        )
        self.scale_head = nn.Linear(feature_width, 1)

        self.register_buffer(
            "horizon_location_factor", torch.tensor(float(horizon_steps))
        )
        self.register_buffer(
            "horizon_variance_factor", torch.tensor(variance_steps)
        )
        self.register_buffer("uncertainty_scale", torch.tensor(1.0))
        self.nu_raw = nn.Parameter(
            torch.tensor(
                _inverse_softplus(float(student_t_df) - 2.0001),
                dtype=torch.float32,
            )
        )
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for module in self.backbone:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        self.location_head.reset_parameters()
        nn.init.zeros_(self.scale_head.weight)

        desired_per_step_variance = 1.0 / float(self.horizon_variance_factor)
        initial_log_variance = min(
            LOG_VARIANCE_MAX - 1e-4,
            max(LOG_VARIANCE_MIN + 1e-4, math.log(desired_per_step_variance)),
        )
        fraction = (
            (initial_log_variance - LOG_VARIANCE_MIN) / LOG_VARIANCE_RANGE
        )
        nn.init.constant_(
            self.scale_head.bias,
            math.log(fraction / (1.0 - fraction)),
        )

    def student_t_df(self) -> torch.Tensor:
        return 2.0001 + torch.nn.functional.softplus(self.nu_raw)

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(device=self.nu_raw.device, dtype=torch.float32)
        if x.dim() == 3:
            expected = (self.window_size, self.num_features)
            if tuple(x.shape[1:]) != expected:
                raise ValueError(
                    f"expected input shape (*, {expected[0]}, {expected[1]}), "
                    f"got {tuple(x.shape)}"
                )
            x = x.reshape(x.shape[0], -1)
        elif x.dim() == 2:
            expected_width = self.window_size * self.num_features
            if x.shape[1] != expected_width:
                raise ValueError(
                    f"expected flattened width {expected_width}, got {x.shape[1]}"
                )
        else:
            raise ValueError("input must be a 2D batch or a 3D window batch")
        return self.feature_norm(self.backbone(x))

    def _return_distribution(
        self,
        location_mean: torch.Tensor,
        location_variance: torch.Tensor,
        raw_scale: torch.Tensor,
        *,
        include_probabilities: bool,
    ) -> dict[str, torch.Tensor]:
        df = self.student_t_df()
        result = student_t_moment_match(
            location_mean,
            location_variance,
            raw_scale,
            df,
            self.horizon_location_factor,
            self.horizon_variance_factor,
            self.uncertainty_scale,
        )
        result["conditional_student_t_scale"] = torch.sqrt(
            result["aleatoric_var"].clamp_min(EPS_VARIANCE)
            * (df - 2.0)
            / df
        )
        if include_probabilities:
            p_up, p_down = student_t_direction_probability(
                result["location"], result["student_t_scale"], df
            )
            result["p_up"] = p_up
            result["p_down"] = p_down
        return result

    def forward_pfp_train(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self._features(x)
        location_mean, location_variance = (
            self.location_head.forward_probabilistic_deterministic(features)
        )
        result = self._return_distribution(
            location_mean,
            location_variance,
            self.scale_head(features),
            include_probabilities=False,
        )
        result["log_var"] = result["total_var"].clamp_min(EPS_VARIANCE).log()
        result["kl"] = self.location_head.kl_divergence()
        return result

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.forward_pfp_train(x)

    @torch.no_grad()
    def predict_with_pfp(
        self,
        x: torch.Tensor,
        *,
        include_intervals: bool = True,
    ) -> dict[str, torch.Tensor]:
        was_training = self.training
        self.eval()
        try:
            features = self._features(x)
            location_mean, location_variance = (
                self.location_head.forward_probabilistic_deterministic(features)
            )
            result = self._return_distribution(
                location_mean,
                location_variance,
                self.scale_head(features),
                include_probabilities=True,
            )
            if include_intervals:
                for probability, key in (
                    (0.975, "pred_interval_95"),
                    (0.90, "pred_interval_80"),
                ):
                    quantile = student_t_quantile(
                        probability, result["student_t_df"]
                    )
                    half_width = quantile * result["student_t_scale"]
                    result[key] = {
                        "lower": result["location"] - half_width,
                        "upper": result["location"] + half_width,
                    }
            return result
        finally:
            self.train(was_training)

    def kl_divergence(self) -> torch.Tensor:
        return self.location_head.kl_divergence()

    def posterior_width_diagnostics(self) -> dict[str, float]:
        with torch.no_grad():
            weight_std = self.location_head.std_floor + torch.nn.functional.softplus(
                self.location_head.weight_rho
            )
            bias_std = self.location_head.std_floor + torch.nn.functional.softplus(
                self.location_head.bias_rho
            )
            posterior_std = torch.cat((weight_std.flatten(), bias_std.flatten()))
            return {
                "posterior_std_mean": float(posterior_std.mean()),
                "posterior_std_min": float(posterior_std.min()),
                "posterior_std_max": float(posterior_std.max()),
                "prior_std": math.sqrt(float(self.location_head.prior_var)),
            }
