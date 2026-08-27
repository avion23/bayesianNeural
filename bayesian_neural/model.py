"""Deterministic feature extractor with one dense Gaussian Bayesian head."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .probability import (
    inverse_softplus,
    positive_scale,
    predictive_scale_from_variance,
)


@dataclass(frozen=True, slots=True)
class ModelOutput:
    """Predictive moments in normalized target units."""

    location: torch.Tensor
    location_variance: torch.Tensor
    conditional_scale: torch.Tensor
    aleatoric_variance: torch.Tensor
    total_variance: torch.Tensor
    predictive_scale: torch.Tensor
    degrees_of_freedom: torch.Tensor
    kl_divergence: torch.Tensor


class FullCovarianceGaussianHead(nn.Module):
    """Scalar Bayesian linear head with ``q(w)=Normal(mean, L L^T)``.

    A constant feature is appended internally, so the bias participates in the
    same dense posterior. The Cholesky representation guarantees a positive
    definite covariance and gives exact conditional location moments and an
    analytical KL to an isotropic Gaussian prior.
    """

    def __init__(
        self,
        input_features: int,
        prior_std: float,
        posterior_std_init: float,
        std_floor: float = 1e-6,
    ) -> None:
        super().__init__()
        if input_features <= 0:
            raise ValueError("input_features must be positive")
        if prior_std <= 0.0:
            raise ValueError("prior_std must be positive")
        if posterior_std_init <= std_floor:
            raise ValueError("posterior_std_init must exceed std_floor")

        self.input_features = int(input_features)
        self.dimension = self.input_features + 1
        rows, columns = torch.tril_indices(self.dimension, self.dimension)
        diagonal_mask = rows == columns
        self.register_buffer("_rows", rows)
        self.register_buffer("_columns", columns)
        self.register_buffer("_diagonal_mask", diagonal_mask)
        self.register_buffer("_std_floor", torch.tensor(float(std_floor)))
        self.register_buffer("_prior_variance", torch.tensor(prior_std**2))
        self.register_buffer(
            "_prior_log_variance", torch.tensor(2.0 * math.log(prior_std))
        )
        self._posterior_std_init = float(posterior_std_init)

        self.mean = nn.Parameter(torch.zeros(self.dimension))
        self.raw_scale_tril = nn.Parameter(torch.zeros(rows.numel()))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        diagonal_raw = inverse_softplus(
            self._posterior_std_init - float(self._std_floor)
        )
        with torch.no_grad():
            self.mean.zero_()
            self.raw_scale_tril.zero_()
            self.raw_scale_tril[self._diagonal_mask] = diagonal_raw

    @property
    def prior_std(self) -> float:
        return math.sqrt(float(self._prior_variance))

    def scale_tril(self) -> torch.Tensor:
        diagonal_values = self._std_floor + F.softplus(self.raw_scale_tril)
        values = torch.where(
            self._diagonal_mask,
            diagonal_values,
            self.raw_scale_tril,
        )
        matrix = values.new_zeros((self.dimension, self.dimension))
        return matrix.index_put((self._rows, self._columns), values)

    def _augment(self, features: torch.Tensor) -> torch.Tensor:
        if features.dim() != 2 or features.shape[1] != self.input_features:
            raise ValueError(
                f"expected [batch, {self.input_features}] features, "
                f"got {tuple(features.shape)}"
            )
        ones = torch.ones(
            (features.shape[0], 1),
            dtype=features.dtype,
            device=features.device,
        )
        return torch.cat((features, ones), dim=1)

    def moments(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        augmented = self._augment(features)
        scale_tril = self.scale_tril()
        location = augmented @ self.mean
        projected = augmented @ scale_tril
        variance = projected.square().sum(dim=1)
        return location, variance

    def kl_divergence(self) -> torch.Tensor:
        scale_tril = self.scale_tril()
        trace = scale_tril.square().sum()
        squared_mean = self.mean.square().sum()
        log_determinant = 2.0 * torch.log(
            torch.diagonal(scale_tril)
        ).sum()
        dimension = self.mean.new_tensor(float(self.dimension))
        return 0.5 * (
            (trace + squared_mean) / self._prior_variance
            - dimension
            + dimension * self._prior_log_variance
            - log_determinant
        )

    def marginal_std(self) -> torch.Tensor:
        scale_tril = self.scale_tril()
        return torch.sqrt(scale_tril.square().sum(dim=1))


_ACTIVATIONS: dict[str, Callable[[], nn.Module]] = {
    "relu": nn.ReLU,
    "silu": nn.SiLU,
    "tanh": nn.Tanh,
}


class BayesianReturnModel(nn.Module):
    """Neural-linear Student-t return model without stochastic forward passes."""

    def __init__(
        self,
        window_size: int,
        num_features: int,
        hidden_sizes: tuple[int, ...],
        activation: str,
        prior_std: float,
        posterior_std_init: float,
        student_t_df: float,
        minimum_scale: float,
    ) -> None:
        super().__init__()
        if window_size <= 0 or num_features <= 0:
            raise ValueError("window_size and num_features must be positive")
        if not hidden_sizes or any(width <= 0 for width in hidden_sizes):
            raise ValueError("hidden_sizes must contain positive widths")
        if activation not in _ACTIVATIONS:
            raise ValueError(f"unsupported activation: {activation}")
        if student_t_df <= 2.0:
            raise ValueError("student_t_df must be greater than two")
        if minimum_scale <= 0.0:
            raise ValueError("minimum_scale must be positive")

        self.window_size = int(window_size)
        self.num_features = int(num_features)
        self.hidden_sizes = tuple(int(width) for width in hidden_sizes)
        self.activation_name = activation
        self.minimum_scale = float(minimum_scale)

        widths = [self.window_size * self.num_features, *self.hidden_sizes]
        layers: list[nn.Module] = []
        for input_width, output_width in zip(widths, widths[1:]):
            layers.append(nn.Linear(input_width, output_width))
            layers.append(_ACTIVATIONS[activation]())
        self.feature_extractor = nn.Sequential(*layers)
        feature_width = widths[-1]
        # This fixes feature scale before the Bayesian prior. Without it, a
        # point-estimated backbone can inflate h and shrink w, evading the KL.
        self.feature_normalizer = nn.LayerNorm(
            feature_width, elementwise_affine=False
        )
        self.location_head = FullCovarianceGaussianHead(
            feature_width,
            prior_std=prior_std,
            posterior_std_init=posterior_std_init,
        )
        self.scale_head = nn.Linear(feature_width, 1)
        self.register_buffer(
            "degrees_of_freedom", torch.tensor(float(student_t_df))
        )
        self._reset_point_parameters()

    def _reset_point_parameters(self) -> None:
        for module in self.feature_extractor:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        nn.init.zeros_(self.scale_head.weight)
        initial_scale = max(1.0, 2.0 * self.minimum_scale)
        initial_raw = inverse_softplus(initial_scale - self.minimum_scale)
        nn.init.constant_(self.scale_head.bias, initial_raw)

    def features(self, inputs: torch.Tensor) -> torch.Tensor:
        inputs = inputs.to(
            device=self.scale_head.weight.device,
            dtype=self.scale_head.weight.dtype,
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
        return self.feature_normalizer(self.feature_extractor(flat))

    def forward(self, inputs: torch.Tensor) -> ModelOutput:
        features = self.features(inputs)
        location, location_variance = self.location_head.moments(features)
        conditional_scale = positive_scale(
            self.scale_head(features).squeeze(-1), self.minimum_scale
        )
        df = self.degrees_of_freedom.to(dtype=location.dtype)
        aleatoric_variance = conditional_scale.square() * df / (df - 2.0)
        total_variance = (
            aleatoric_variance + location_variance.clamp_min(0.0)
        )
        predictive_scale = predictive_scale_from_variance(total_variance, df)
        return ModelOutput(
            location=location,
            location_variance=location_variance,
            conditional_scale=conditional_scale,
            aleatoric_variance=aleatoric_variance,
            total_variance=total_variance,
            predictive_scale=predictive_scale,
            degrees_of_freedom=df,
            kl_divergence=self.location_head.kl_divergence(),
        )

    @torch.no_grad()
    def predict(self, inputs: torch.Tensor) -> ModelOutput:
        was_training = self.training
        self.eval()
        try:
            return self(inputs)
        finally:
            self.train(was_training)

    def posterior_diagnostics(self) -> dict[str, float]:
        with torch.no_grad():
            std = self.location_head.marginal_std()
            return {
                "posterior_std_mean": float(std.mean()),
                "posterior_std_min": float(std.min()),
                "posterior_std_max": float(std.max()),
                "prior_std": self.location_head.prior_std,
            }

    def count_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
