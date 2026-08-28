"""Deterministic temporal features with an exact conjugate Bayesian head."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn

from .probability import (
    inverse_softplus,
    positive_precision,
    positive_std,
    student_t_predictive_parameters,
)


@dataclass(frozen=True, slots=True)
class ModelOutput:
    location: torch.Tensor
    predictive_scale: torch.Tensor
    degrees_of_freedom: torch.Tensor
    epistemic_variance: torch.Tensor
    aleatoric_variance: torch.Tensor
    total_variance: torch.Tensor
    total_std: torch.Tensor
    relative_noise_std: torch.Tensor
    leverage: torch.Tensor


_ACTIVATIONS: dict[str, Callable[[], nn.Module]] = {
    "relu": nn.ReLU,
    "silu": nn.SiLU,
    "tanh": nn.Tanh,
}


class BayesianReturnModel(nn.Module):
    """Neural-linear model with an exact Normal-Inverse-Gamma posterior.

    The neural feature extractor and relative-noise head are deterministic and
    trained through collapsed log evidence.  Every coefficient of the final
    linear layer, including its bias, is Bayesian.  Final-layer weights and the
    global observation variance are integrated analytically; prediction never
    draws or averages posterior samples.
    """

    def __init__(
        self,
        window_size: int,
        num_features: int,
        hidden_sizes: tuple[int, ...],
        activation: str,
        prior_precision_init: float,
        minimum_relative_noise_std: float,
    ) -> None:
        super().__init__()
        if window_size <= 0 or num_features <= 0:
            raise ValueError("window_size and num_features must be positive")
        if not hidden_sizes or any(width <= 0 for width in hidden_sizes):
            raise ValueError("hidden_sizes must contain positive widths")
        if activation not in _ACTIVATIONS:
            raise ValueError(f"unsupported activation: {activation}")
        if prior_precision_init <= 0.0:
            raise ValueError("prior_precision_init must be positive")
        if minimum_relative_noise_std <= 0.0:
            raise ValueError("minimum_relative_noise_std must be positive")

        self.window_size = int(window_size)
        self.num_features = int(num_features)
        self.hidden_sizes = tuple(int(width) for width in hidden_sizes)
        self.activation_name = activation
        self.minimum_relative_noise_std = float(minimum_relative_noise_std)

        widths = [self.window_size * self.num_features, *self.hidden_sizes]
        modules: list[nn.Module] = []
        for input_width, output_width in zip(widths, widths[1:]):
            modules.append(nn.Linear(input_width, output_width))
            modules.append(_ACTIVATIONS[activation]())
        self.feature_extractor = nn.Sequential(*modules)
        self.feature_width = widths[-1]

        # A direct last-bar path makes the dominant short-memory signal cheap to
        # represent and prevents the flattened MLP from having to rediscover it.
        self.last_bar_projection = nn.Linear(
            self.num_features,
            self.feature_width,
            bias=False,
        )
        self.relative_noise_head = nn.Linear(self.feature_width, 1)

        dimension = self.feature_width + 1
        initial_raw_precision = inverse_softplus(prior_precision_init)
        self.raw_prior_precision = nn.Parameter(
            torch.full((dimension,), initial_raw_precision, dtype=torch.float32)
        )

        self.register_buffer("posterior_mean", torch.zeros(dimension))
        self.register_buffer(
            "posterior_precision_cholesky",
            torch.eye(dimension) * math.sqrt(prior_precision_init),
        )
        self.register_buffer("posterior_variance_shape", torch.tensor(2.5))
        self.register_buffer("posterior_variance_scale", torch.tensor(1.5))
        self.register_buffer("posterior_fitted", torch.tensor(False))
        self._reset_point_parameters()

    @property
    def posterior_dimension(self) -> int:
        return self.feature_width + 1

    def _reset_point_parameters(self) -> None:
        for module in self.feature_extractor:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        nn.init.xavier_uniform_(self.last_bar_projection.weight)
        nn.init.zeros_(self.relative_noise_head.weight)
        # Relative noise starts at one.  Global variance is handled by the
        # inverse-gamma variable, so this head learns only conditional ratios.
        initial_raw = inverse_softplus(
            1.0 - self.minimum_relative_noise_std
        )
        nn.init.constant_(self.relative_noise_head.bias, initial_raw)

    def prior_precision(self) -> torch.Tensor:
        return positive_precision(self.raw_prior_precision)

    def features(self, inputs: torch.Tensor) -> torch.Tensor:
        inputs = inputs.to(
            device=self.relative_noise_head.weight.device,
            dtype=self.relative_noise_head.weight.dtype,
        )
        if inputs.dim() != 3:
            raise ValueError("inputs must have shape [batch, window, features]")
        expected = (self.window_size, self.num_features)
        if tuple(inputs.shape[1:]) != expected:
            raise ValueError(
                f"expected input shape [batch, {expected[0]}, {expected[1]}], "
                f"got {tuple(inputs.shape)}"
            )
        flat = inputs.reshape(inputs.shape[0], -1)
        hidden = self.feature_extractor(flat)
        hidden = hidden + self.last_bar_projection(inputs[:, -1, :])
        # Fix the RMS scale seen by the Bayesian prior.  This removes the
        # h->c h, w->w/c escape direction without forcing feature sums to zero.
        rms = torch.sqrt(hidden.square().mean(dim=1, keepdim=True) + 1e-8)
        return hidden / rms

    def design_and_noise(
        self,
        inputs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.features(inputs)
        ones = torch.ones(
            (features.shape[0], 1),
            dtype=features.dtype,
            device=features.device,
        )
        design = torch.cat((features, ones), dim=1)
        raw_noise = self.relative_noise_head(features).squeeze(-1)
        relative_noise_std = positive_std(
            raw_noise,
            self.minimum_relative_noise_std,
        )
        return design, relative_noise_std, raw_noise

    def set_posterior(
        self,
        mean: torch.Tensor,
        precision_cholesky: torch.Tensor,
        variance_shape: torch.Tensor,
        variance_scale: torch.Tensor,
    ) -> None:
        if mean.shape != self.posterior_mean.shape:
            raise ValueError("posterior mean has the wrong shape")
        if precision_cholesky.shape != self.posterior_precision_cholesky.shape:
            raise ValueError("posterior precision Cholesky has the wrong shape")
        if variance_shape.numel() != 1 or variance_scale.numel() != 1:
            raise ValueError("posterior variance parameters must be scalar")
        values = (mean, precision_cholesky, variance_shape, variance_scale)
        if any(not torch.isfinite(value).all() for value in values):
            raise ValueError("posterior contains non-finite values")
        if torch.any(torch.diagonal(precision_cholesky) <= 0.0):
            raise ValueError("posterior precision Cholesky must be positive")
        if bool(variance_shape <= 1.0) or bool(variance_scale <= 0.0):
            raise ValueError("posterior variance parameters are invalid")
        with torch.no_grad():
            self.posterior_mean.copy_(mean.to(self.posterior_mean))
            self.posterior_precision_cholesky.copy_(
                precision_cholesky.to(self.posterior_precision_cholesky)
            )
            self.posterior_variance_shape.copy_(
                variance_shape.to(self.posterior_variance_shape)
            )
            self.posterior_variance_scale.copy_(
                variance_scale.to(self.posterior_variance_scale)
            )
            self.posterior_fitted.fill_(True)

    def clear_posterior(
        self,
        variance_shape_prior: float,
        variance_scale_prior: float,
    ) -> None:
        prior_precision = self.prior_precision().detach()
        with torch.no_grad():
            self.posterior_mean.zero_()
            self.posterior_precision_cholesky.zero_()
            self.posterior_precision_cholesky.diagonal().copy_(
                torch.sqrt(prior_precision).to(
                    self.posterior_precision_cholesky
                )
            )
            self.posterior_variance_shape.fill_(variance_shape_prior)
            self.posterior_variance_scale.fill_(variance_scale_prior)
            self.posterior_fitted.fill_(False)

    def forward(self, inputs: torch.Tensor) -> ModelOutput:
        if not bool(self.posterior_fitted):
            raise RuntimeError("Bayesian posterior has not been conditioned")
        design, relative_noise_std, _ = self.design_and_noise(inputs)
        (
            location,
            predictive_scale,
            degrees_of_freedom,
            epistemic,
            aleatoric,
            total,
            leverage,
        ) = student_t_predictive_parameters(
            design,
            relative_noise_std,
            self.posterior_mean,
            self.posterior_precision_cholesky,
            self.posterior_variance_shape,
            self.posterior_variance_scale,
        )
        return ModelOutput(
            location=location,
            predictive_scale=predictive_scale,
            degrees_of_freedom=degrees_of_freedom,
            epistemic_variance=epistemic,
            aleatoric_variance=aleatoric,
            total_variance=total,
            total_std=torch.sqrt(total),
            relative_noise_std=relative_noise_std,
            leverage=leverage,
        )

    @torch.no_grad()
    def predict(self, inputs: torch.Tensor) -> ModelOutput:
        was_training = self.training
        self.eval()
        try:
            return self(inputs)
        finally:
            self.train(was_training)

    def posterior_covariance_scale(self) -> torch.Tensor:
        identity = torch.eye(
            self.posterior_dimension,
            dtype=self.posterior_precision_cholesky.dtype,
            device=self.posterior_precision_cholesky.device,
        )
        return torch.cholesky_solve(
            identity,
            self.posterior_precision_cholesky,
        )

    def posterior_diagnostics(self) -> dict[str, float]:
        with torch.no_grad():
            covariance_scale = self.posterior_covariance_scale()
            expected_global_variance = (
                self.posterior_variance_scale
                / (self.posterior_variance_shape - 1.0)
            )
            marginal_std = torch.sqrt(
                torch.diagonal(covariance_scale).clamp_min(0.0)
                * expected_global_variance
            )
            prior_precision = self.prior_precision()
            return {
                "posterior_std_mean": float(marginal_std.mean()),
                "posterior_std_min": float(marginal_std.min()),
                "posterior_std_max": float(marginal_std.max()),
                "prior_precision_min": float(prior_precision.min()),
                "prior_precision_mean": float(prior_precision.mean()),
                "prior_precision_max": float(prior_precision.max()),
                "posterior_variance_shape": float(
                    self.posterior_variance_shape
                ),
                "posterior_variance_scale": float(
                    self.posterior_variance_scale
                ),
                "predictive_degrees_of_freedom": float(
                    2.0 * self.posterior_variance_shape
                ),
                "posterior_dimension": float(self.posterior_dimension),
            }

    def count_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
