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
import torch.nn.functional as F

from canonical_bnn import (
    EPS_VARIANCE,
    LOG_VARIANCE_MAX,
    LOG_VARIANCE_MIN,
    LOG_VARIANCE_RANGE,
    student_t_moment_match,
)
from canonical_bnn.student_t_math import student_t_quantile

MODEL_TYPE = "bayesian_last_layer"
MODEL_SCHEMA_VERSION = 4

_ACTIVATIONS: dict[str, Callable[[], nn.Module]] = {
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


class FullCovarianceGaussianHead(nn.Module):
    """Scalar Bayesian linear head with a dense Gaussian posterior.

    Bias is represented by appending one constant feature. The covariance is
    ``L L^T`` with an unconstrained lower triangle and softplus diagonal. This
    keeps every posterior parameter identifiable and gives exact location
    moments and analytical KL for an isotropic Gaussian prior.
    """

    def __init__(
        self,
        input_features: int,
        *,
        prior_std: float,
        rho_init: float,
        std_floor: float = 1e-6,
    ) -> None:
        super().__init__()
        if input_features <= 0:
            raise ValueError("input_features must be positive")
        if prior_std <= 0.0:
            raise ValueError("prior_std must be positive")
        if std_floor <= 0.0:
            raise ValueError("std_floor must be positive")

        self.input_features = int(input_features)
        self.dimension = self.input_features + 1
        self.rho_init = float(rho_init)
        rows, columns = torch.tril_indices(self.dimension, self.dimension)
        diagonal = rows == columns
        self.register_buffer("tril_rows", rows)
        self.register_buffer("tril_columns", columns)
        self.register_buffer("tril_diagonal", diagonal)
        self.register_buffer("std_floor", torch.tensor(float(std_floor)))
        prior_variance = float(prior_std) ** 2
        self.register_buffer("prior_var", torch.tensor(prior_variance))
        self.register_buffer("prior_log_var", torch.tensor(math.log(prior_variance)))

        self.mean = nn.Parameter(torch.zeros(self.dimension))
        self.raw_scale_tril = nn.Parameter(torch.zeros(rows.numel()))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            self.mean.zero_()
            self.raw_scale_tril.zero_()
            self.raw_scale_tril[self.tril_diagonal] = self.rho_init

    def scale_tril(self) -> torch.Tensor:
        values = torch.where(
            self.tril_diagonal,
            self.std_floor + F.softplus(self.raw_scale_tril),
            self.raw_scale_tril,
        )
        result = values.new_zeros((self.dimension, self.dimension))
        return result.index_put(
            (self.tril_rows, self.tril_columns), values
        )

    def _augment(self, features: torch.Tensor) -> torch.Tensor:
        features = features.to(device=self.mean.device, dtype=torch.float32)
        if features.dim() != 2 or features.shape[1] != self.input_features:
            raise ValueError(
                f"expected features [batch, {self.input_features}], "
                f"got {tuple(features.shape)}"
            )
        return torch.cat(
            (features, torch.ones_like(features[:, :1])), dim=1
        )

    def forward_probabilistic_deterministic(
        self, features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        augmented = self._augment(features)
        scale_tril = self.scale_tril()
        location = augmented @ self.mean
        projected = augmented @ scale_tril
        variance = projected.square().sum(dim=1)
        return location.unsqueeze(1), variance.unsqueeze(1)

    def kl_divergence(self) -> torch.Tensor:
        scale_tril = self.scale_tril()
        trace = scale_tril.square().sum()
        squared_mean = self.mean.square().sum()
        log_determinant = 2.0 * torch.log(
            torch.diagonal(scale_tril)
        ).sum()
        dimension = self.mean.new_tensor(float(self.dimension))
        return 0.5 * (
            (trace + squared_mean) / self.prior_var
            - dimension
            + dimension * self.prior_log_var
            - log_determinant
        )

    def marginal_std(self) -> torch.Tensor:
        scale_tril = self.scale_tril()
        return torch.sqrt(scale_tril.square().sum(dim=1))


class BayesianReturnModel(nn.Module):
    """Deterministic MLP plus one analytical Bayesian location head."""

    model_type = MODEL_TYPE
    schema_version = MODEL_SCHEMA_VERSION

    def __init__(
        self,
        window_size: int,
        hidden_sizes: list[int] | tuple[int, ...] | None = None,
        prior_std: float = 0.1,
        num_features: int = 5,
        activation: str = "silu",
        rho_init: float = -2.0,
        horizon_steps: float = 1.0,
        horizon_variance_steps: float | None = None,
        student_t_df: float = 4.0,
    ) -> None:
        super().__init__()
        if window_size <= 0 or num_features <= 0:
            raise ValueError("window_size and num_features must be positive")
        if prior_std <= 0.0:
            raise ValueError("prior_std must be positive")
        if student_t_df <= 2.0001:
            raise ValueError("student_t_df must be greater than 2.0001")
        if horizon_steps <= 0.0:
            raise ValueError("horizon_steps must be positive")

        hidden_sizes = list(hidden_sizes or [128, 64])
        if not hidden_sizes or any(width <= 0 for width in hidden_sizes):
            raise ValueError("hidden_sizes must contain positive widths")

        variance_steps = (
            float(horizon_steps)
            if horizon_variance_steps is None
            else float(horizon_variance_steps)
        )
        if variance_steps <= 0.0:
            raise ValueError("horizon_variance_steps must be positive")

        self.window_size = int(window_size)
        self.num_features = int(num_features)
        self.activation_name = activation

        widths = [self.window_size * self.num_features, *hidden_sizes]
        modules: list[nn.Module] = []
        for input_width, output_width in zip(widths, widths[1:]):
            modules.append(nn.Linear(input_width, output_width))
            modules.append(_make_activation(activation))
        self.backbone = nn.Sequential(*modules)
        feature_width = widths[-1]
        # Fix the norm seen by the Bayesian prior. Without this constraint, a
        # point-estimated backbone can inflate h and shrink w, evading the KL.
        self.register_buffer(
            "feature_norm_target", torch.tensor(math.sqrt(feature_width))
        )

        self.location_head = FullCovarianceGaussianHead(
            feature_width,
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
        return 2.0001 + F.softplus(self.nu_raw)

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
        features = self.backbone(x)
        return F.normalize(features, dim=1, eps=1e-8) * self.feature_norm_target

    def _return_distribution(
        self,
        location_mean: torch.Tensor,
        location_variance: torch.Tensor,
        raw_scale: torch.Tensor,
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
        uncalibrated_aleatoric = result["aleatoric_var"]
        uncalibrated_epistemic = result["epistemic_var"]
        calibration_variance = self.uncertainty_scale.square()
        result["uncalibrated_aleatoric_var"] = uncalibrated_aleatoric
        result["uncalibrated_epistemic_var"] = uncalibrated_epistemic
        result["aleatoric_var"] = (
            uncalibrated_aleatoric * calibration_variance
        )
        result["epistemic_var"] = (
            uncalibrated_epistemic * calibration_variance
        )
        result["conditional_student_t_scale"] = torch.sqrt(
            uncalibrated_aleatoric.clamp_min(EPS_VARIANCE)
            * (df - 2.0)
            / df
        )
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
            posterior_std = self.location_head.marginal_std()
            return {
                "posterior_std_mean": float(posterior_std.mean()),
                "posterior_std_min": float(posterior_std.min()),
                "posterior_std_max": float(posterior_std.max()),
                "prior_std": math.sqrt(float(self.location_head.prior_var)),
            }
