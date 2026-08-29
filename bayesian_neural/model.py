"""Causal temporal encoder with exact Bayesian static and dynamic heads."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .probability import (
    DynamicState,
    PredictiveMoments,
    StaticPosterior,
    bounded_value,
    dynamic_predict,
    inverse_bounded_value,
    static_predictive,
)

_ACTIVATIONS: dict[str, Callable[[], nn.Module]] = {
    "relu": nn.ReLU,
    "silu": nn.SiLU,
    "tanh": nn.Tanh,
}


class CausalResidualBlock(nn.Module):
    """Depthwise causal convolution followed by explicit channel mixing."""

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dilation: int,
        activation: str,
    ) -> None:
        super().__init__()
        self.left_padding = (kernel_size - 1) * dilation
        self.depthwise = nn.Conv1d(
            channels,
            channels,
            kernel_size,
            dilation=dilation,
            groups=channels,
            bias=False,
        )
        self.mix = nn.Conv1d(channels, channels, 1)
        self.activation = _ACTIVATIONS[activation]()
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.depthwise.weight, nonlinearity="linear")
        nn.init.xavier_uniform_(self.mix.weight)
        nn.init.zeros_(self.mix.bias)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        padded = F.pad(value, (self.left_padding, 0))
        length = value.shape[-1]
        weights = self.depthwise.weight[:, 0]
        hidden = padded[:, :, :length] * weights[:, 0].view(1, -1, 1)
        dilation = self.depthwise.dilation[0]
        for index in range(1, weights.shape[1]):
            hidden = torch.addcmul(
                hidden,
                padded[:, :, index * dilation : index * dilation + length],
                weights[:, index].view(1, -1, 1),
            )
        hidden = self.activation(hidden)
        hidden = F.linear(
            hidden.transpose(1, 2), self.mix.weight[:, :, 0], self.mix.bias
        ).transpose(1, 2)
        return (value + hidden) * (2.0**-0.5)


class TemporalEncoder(nn.Module):
    """Small TCN whose final representation is bounded but not normalized."""

    def __init__(
        self,
        num_features: int,
        channels: int,
        blocks: int,
        kernel_size: int,
        activation: str,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Conv1d(num_features, channels, 1)
        self.blocks = nn.ModuleList(
            CausalResidualBlock(
                channels,
                kernel_size,
                dilation=2**index,
                activation=activation,
            )
            for index in range(blocks)
        )
        self.activation = _ACTIVATIONS[activation]()
        nn.init.xavier_uniform_(self.input_projection.weight)
        nn.init.zeros_(self.input_projection.bias)

    @property
    def output_width(self) -> int:
        # Two explicit extrapolation coordinates preserve distance information
        # after the learned TCN summaries saturate.
        return 3 * self.input_projection.out_channels + 2

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = F.linear(
            inputs, self.input_projection.weight[:, :, 0], self.input_projection.bias
        ).transpose(1, 2)
        hidden = self.activation(hidden)
        for block in self.blocks:
            hidden = block(hidden)
        last = hidden[:, :, -1]
        mean = hidden.mean(dim=2)
        slope = hidden[:, :, -1] - hidden[:, :, 0]
        learned = torch.tanh(torch.cat((last, mean, slope), dim=1))
        # Inputs are normalized with train-only robust statistics. These two
        # slowly unbounded coordinates make last-layer leverage increase under
        # gross extrapolation instead of collapsing every far-away input onto
        # the same tanh boundary.
        input_rms = torch.sqrt(inputs.square().mean(dim=(1, 2)) + 1e-12)
        input_peak = inputs.abs().amax(dim=(1, 2))
        extrapolation = torch.stack(
            (torch.log1p(input_rms), torch.log1p(input_peak)), dim=1
        )
        return torch.cat((learned, extrapolation), dim=1)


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


class BayesianReturnModel(nn.Module):
    """Sampling-free Rich-BLL with an exact dynamic conjugate head.

    The finite temporal encoder and relative-noise map are deterministic. The
    Rich-BLL feature transform is a deterministic approximation to full-network
    eNTK uncertainty. Conditional on that feature map, all final-layer weights,
    the random-walk state, and the global observation variance use exact
    Normal-Inverse-Gamma inference.
    """

    def __init__(
        self,
        window_size: int,
        num_features: int,
        encoder_channels: int,
        encoder_blocks: int,
        kernel_size: int,
        activation: str,
        prior_precision: float,
        variance_shape_prior: float,
        variance_scale_prior: float,
        process_std_init: float,
        minimum_process_std: float,
        maximum_process_std: float,
        variance_discount_init: float,
        minimum_variance_discount: float,
        maximum_variance_discount: float,
        relative_noise_log_range: float,
    ) -> None:
        super().__init__()
        if window_size <= 0 or num_features <= 0:
            raise ValueError("window_size and num_features must be positive")
        if activation not in _ACTIVATIONS:
            raise ValueError(f"unsupported activation: {activation}")
        if prior_precision <= 0.0:
            raise ValueError("prior_precision must be positive")
        if variance_shape_prior <= 1.0 or variance_scale_prior <= 0.0:
            raise ValueError("invalid inverse-gamma prior")
        if not minimum_process_std < process_std_init < maximum_process_std:
            raise ValueError("process standard-deviation bounds are invalid")
        if not (
            0.0
            < minimum_variance_discount
            < variance_discount_init
            < maximum_variance_discount
            < 1.0
        ):
            raise ValueError("variance-discount bounds are invalid")
        if minimum_variance_discount * variance_shape_prior <= 1.0:
            raise ValueError("variance-discount prior has no finite variance")
        if relative_noise_log_range <= 0.0:
            raise ValueError("relative_noise_log_range must be positive")

        self.window_size = int(window_size)
        self.num_features = int(num_features)
        self.minimum_process_std = float(minimum_process_std)
        self.maximum_process_std = float(maximum_process_std)
        self.minimum_variance_discount = float(minimum_variance_discount)
        self.maximum_variance_discount = float(maximum_variance_discount)
        self.relative_noise_log_range = float(relative_noise_log_range)

        self.encoder = TemporalEncoder(
            num_features,
            encoder_channels,
            encoder_blocks,
            kernel_size,
            activation,
        )
        self.feature_width = self.encoder.output_width
        # No bias: a separate global variance already owns the common noise
        # scale. tanh bounds conditional log-scale ratios around one.
        self.relative_noise_head = nn.Linear(
            self.feature_width,
            1,
            bias=False,
        )
        nn.init.zeros_(self.relative_noise_head.weight)

        self.raw_process_std = nn.Parameter(
            torch.tensor(
                inverse_bounded_value(
                    process_std_init,
                    minimum_process_std,
                    maximum_process_std,
                ),
                dtype=torch.float32,
            )
        )
        self.raw_variance_discount = nn.Parameter(
            torch.tensor(
                inverse_bounded_value(
                    variance_discount_init,
                    minimum_variance_discount,
                    maximum_variance_discount,
                ),
                dtype=torch.float32,
            )
        )
        self.register_buffer(
            "prior_precision_value",
            torch.tensor(float(prior_precision), dtype=torch.float64),
        )
        self.register_buffer(
            "variance_shape_prior",
            torch.tensor(float(variance_shape_prior), dtype=torch.float64),
        )
        self.register_buffer(
            "variance_scale_prior",
            torch.tensor(float(variance_scale_prior), dtype=torch.float64),
        )

        dimension = self.feature_width + 1
        self.register_buffer(
            "rich_transform",
            torch.eye(dimension, dtype=torch.float64),
        )
        self.register_buffer("rich_fitted", torch.tensor(False))

        self.register_buffer(
            "static_mean",
            torch.zeros(dimension, dtype=torch.float64),
        )
        self.register_buffer(
            "static_precision_cholesky",
            torch.eye(dimension, dtype=torch.float64) * math.sqrt(prior_precision),
        )
        self.register_buffer(
            "static_variance_shape",
            torch.tensor(float(variance_shape_prior), dtype=torch.float64),
        )
        self.register_buffer(
            "static_variance_scale",
            torch.tensor(float(variance_scale_prior), dtype=torch.float64),
        )
        self.register_buffer("static_fitted", torch.tensor(False))

        self.register_buffer(
            "dynamic_mean",
            torch.zeros(dimension, dtype=torch.float64),
        )
        self.register_buffer(
            "dynamic_covariance_scale",
            torch.eye(dimension, dtype=torch.float64) / prior_precision,
        )
        self.register_buffer(
            "dynamic_variance_shape",
            torch.tensor(float(variance_shape_prior), dtype=torch.float64),
        )
        self.register_buffer(
            "dynamic_variance_scale",
            torch.tensor(float(variance_scale_prior), dtype=torch.float64),
        )
        self.register_buffer("dynamic_fitted", torch.tensor(False))

    @property
    def posterior_dimension(self) -> int:
        return self.feature_width + 1

    def prior_precision(self) -> torch.Tensor:
        return self.prior_precision_value

    def process_std(self) -> torch.Tensor:
        return bounded_value(
            self.raw_process_std,
            self.minimum_process_std,
            self.maximum_process_std,
        )

    def process_variance(self) -> torch.Tensor:
        return self.process_std().square()

    def set_process_std(self, value: float) -> None:
        raw = inverse_bounded_value(
            float(value),
            self.minimum_process_std,
            self.maximum_process_std,
        )
        with torch.no_grad():
            self.raw_process_std.fill_(raw)

    def variance_discount(self) -> torch.Tensor:
        return bounded_value(
            self.raw_variance_discount,
            self.minimum_variance_discount,
            self.maximum_variance_discount,
        )

    def set_variance_discount(self, value: float) -> None:
        raw = inverse_bounded_value(
            float(value),
            self.minimum_variance_discount,
            self.maximum_variance_discount,
        )
        with torch.no_grad():
            self.raw_variance_discount.fill_(raw)

    def encoder_parameters(self) -> Iterable[nn.Parameter]:
        return self.encoder.parameters()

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
                f"expected [batch, {expected[0]}, {expected[1]}], "
                f"got {tuple(inputs.shape)}"
            )
        return self.encoder(inputs)

    def raw_design_and_noise(
        self,
        inputs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.features(inputs)
        ones = torch.ones(
            (features.shape[0], 1),
            dtype=features.dtype,
            device=features.device,
        )
        raw_design = torch.cat((features, ones), dim=1)
        log_std = self.relative_noise_log_range * torch.tanh(
            self.relative_noise_head(features).squeeze(-1)
        )
        relative_std = torch.exp(log_std)
        return raw_design, relative_std, log_std, features

    def design_and_noise(
        self,
        inputs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        raw_design, relative_std, log_std, features = self.raw_design_and_noise(inputs)
        # Preserve the float64 Rich metric in the trusted Bayesian core.
        design = raw_design.double()
        if bool(self.rich_fitted):
            design = design @ self.rich_transform
        return design, relative_std.double(), log_std, features

    def set_rich_transform(self, transform: torch.Tensor) -> None:
        if transform.shape != self.rich_transform.shape:
            raise ValueError("rich transform has the wrong shape")
        transform = transform.to(self.rich_transform)
        if not torch.isfinite(transform).all():
            raise ValueError("rich transform contains non-finite values")
        if not torch.allclose(
            transform,
            torch.tril(transform),
            rtol=0.0,
            atol=1e-12,
        ):
            raise ValueError("rich transform must be lower triangular")
        if torch.any(torch.diagonal(transform) <= 0.0):
            raise ValueError("rich transform must have a positive diagonal")
        with torch.no_grad():
            self.rich_transform.copy_(transform)
            self.rich_fitted.fill_(True)

    def clear_rich_transform(self) -> None:
        with torch.no_grad():
            self.rich_transform.copy_(
                torch.eye(
                    self.posterior_dimension,
                    dtype=self.rich_transform.dtype,
                    device=self.rich_transform.device,
                )
            )
            self.rich_fitted.fill_(False)

    def set_static_posterior(self, posterior: StaticPosterior) -> None:
        posterior.validate()
        if posterior.mean.shape != self.static_mean.shape:
            raise ValueError("static posterior has the wrong dimension")
        with torch.no_grad():
            self.static_mean.copy_(posterior.mean.to(self.static_mean))
            self.static_precision_cholesky.copy_(
                posterior.precision_cholesky.to(self.static_precision_cholesky)
            )
            self.static_variance_shape.copy_(
                posterior.variance_shape.to(self.static_variance_shape)
            )
            self.static_variance_scale.copy_(
                posterior.variance_scale.to(self.static_variance_scale)
            )
            self.static_fitted.fill_(True)

    def static_posterior(self) -> StaticPosterior:
        if not bool(self.static_fitted):
            raise RuntimeError("static posterior has not been conditioned")
        return StaticPosterior(
            self.static_mean,
            self.static_precision_cholesky,
            self.static_variance_shape,
            self.static_variance_scale,
            self.static_mean.new_tensor(float("nan")),
        )

    def set_dynamic_state(self, state: DynamicState) -> None:
        state.validate(check_psd=True)
        if state.mean.shape != self.dynamic_mean.shape:
            raise ValueError("dynamic state has the wrong dimension")
        with torch.no_grad():
            self.dynamic_mean.copy_(state.mean.to(self.dynamic_mean))
            self.dynamic_covariance_scale.copy_(
                state.covariance_scale.to(self.dynamic_covariance_scale)
            )
            self.dynamic_variance_shape.copy_(
                state.variance_shape.to(self.dynamic_variance_shape)
            )
            self.dynamic_variance_scale.copy_(
                state.variance_scale.to(self.dynamic_variance_scale)
            )
            self.dynamic_fitted.fill_(True)

    def dynamic_state(self) -> DynamicState:
        if not bool(self.dynamic_fitted):
            raise RuntimeError("dynamic posterior has not been conditioned")
        return DynamicState(
            self.dynamic_mean,
            self.dynamic_covariance_scale,
            self.dynamic_variance_shape,
            self.dynamic_variance_scale,
        )

    def clear_dynamic_state(self) -> None:
        """Reset the optional deployment state after changing filter scalars."""
        with torch.no_grad():
            self.dynamic_mean.zero_()
            self.dynamic_covariance_scale.copy_(
                torch.eye(
                    self.posterior_dimension,
                    dtype=self.dynamic_covariance_scale.dtype,
                    device=self.dynamic_covariance_scale.device,
                )
                / self.prior_precision()
            )
            self.dynamic_variance_shape.copy_(self.variance_shape_prior)
            self.dynamic_variance_scale.copy_(self.variance_scale_prior)
            self.dynamic_fitted.fill_(False)

    def map_output_for_rich(self, inputs: torch.Tensor) -> torch.Tensor:
        if not bool(self.static_fitted):
            raise RuntimeError("static posterior is required before Rich-BLL fitting")
        raw_design, _, _, _ = self.raw_design_and_noise(inputs)
        # The transform is estimated around the trained standard-BLL mean map.
        return raw_design.double() @ self.static_mean.detach().to(raw_design.device)

    def predict_static(self, inputs: torch.Tensor) -> ModelOutput:
        design, relative_std, _, _ = self.design_and_noise(inputs)
        moments = static_predictive(
            design,
            relative_std,
            self.static_posterior(),
        )
        return _model_output(moments, relative_std)

    def predict_dynamic(
        self,
        inputs: torch.Tensor,
        transition_steps: torch.Tensor | None = None,
    ) -> ModelOutput:
        design, relative_std, _, _ = self.design_and_noise(inputs)
        state = self.dynamic_state()
        if transition_steps is None:
            transition_steps = torch.ones(
                design.shape[0], dtype=design.dtype, device=design.device
            )
        transition_steps = torch.as_tensor(
            transition_steps,
            dtype=design.dtype,
            device=design.device,
        ).reshape(-1)
        if transition_steps.shape != (design.shape[0],):
            raise ValueError("transition_steps must contain one value per input")
        process_variance = self.process_variance().double()
        variance_discount = self.variance_discount().double()
        rows: list[PredictiveMoments] = []
        for index in range(design.shape[0]):
            prediction, _ = dynamic_predict(
                design[index],
                relative_std[index],
                state,
                process_variance,
                transition_steps=transition_steps[index],
                variance_discount=variance_discount,
            )
            rows.append(prediction)
        moments = PredictiveMoments(
            torch.stack([value.location for value in rows]),
            torch.stack([value.scale for value in rows]),
            torch.stack([value.degrees_of_freedom for value in rows]),
            torch.stack([value.epistemic_variance for value in rows]),
            torch.stack([value.aleatoric_variance for value in rows]),
            torch.stack([value.total_variance for value in rows]),
            torch.stack([value.leverage for value in rows]),
        )
        return _model_output(moments, relative_std)

    def forward(self, inputs: torch.Tensor) -> ModelOutput:
        return self.predict_dynamic(inputs)

    @torch.no_grad()
    def predict(
        self,
        inputs: torch.Tensor,
        transition_steps: torch.Tensor | None = None,
    ) -> ModelOutput:
        was_training = self.training
        self.eval()
        try:
            return self.predict_dynamic(inputs, transition_steps)
        finally:
            self.train(was_training)

    def validate_conditioned_state(self, *, require_rich: bool) -> None:
        """Validate checkpoint-facing probabilistic state at O(d^3) boundaries."""
        if not bool(self.static_fitted) or not bool(self.dynamic_fitted):
            raise ValueError("model is missing a conditioned posterior")
        self.static_posterior().validate()
        self.dynamic_state().validate(check_psd=True)
        if require_rich and not bool(self.rich_fitted):
            raise ValueError("checkpoint requires a fitted Rich-BLL transform")
        transform = self.rich_transform
        if not torch.isfinite(transform).all():
            raise ValueError("Rich-BLL transform contains non-finite values")
        if not torch.allclose(
            transform,
            torch.tril(transform),
            rtol=0.0,
            atol=1e-12,
        ):
            raise ValueError("Rich-BLL transform is not lower triangular")
        if bool(torch.any(torch.diagonal(transform) <= 0.0)):
            raise ValueError("Rich-BLL transform diagonal must be positive")

    def diagnostics(self) -> dict[str, float]:
        with torch.no_grad():
            metric = self.rich_transform @ self.rich_transform.T
            eigenvalues = torch.linalg.eigvalsh(metric)
            return {
                "posterior_dimension": float(self.posterior_dimension),
                "prior_precision": float(self.prior_precision()),
                "process_std": float(self.process_std()),
                "variance_discount": float(self.variance_discount()),
                "rich_fitted": float(bool(self.rich_fitted)),
                "rich_metric_min_eigenvalue": float(eigenvalues.min()),
                "rich_metric_mean_eigenvalue": float(eigenvalues.mean()),
                "rich_metric_max_eigenvalue": float(eigenvalues.max()),
            }

    def count_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


def _model_output(
    moments: PredictiveMoments,
    relative_noise_std: torch.Tensor,
) -> ModelOutput:
    return ModelOutput(
        location=moments.location,
        predictive_scale=moments.scale,
        degrees_of_freedom=moments.degrees_of_freedom,
        epistemic_variance=moments.epistemic_variance,
        aleatoric_variance=moments.aleatoric_variance,
        total_variance=moments.total_variance,
        total_std=torch.sqrt(moments.total_variance),
        relative_noise_std=relative_noise_std,
        leverage=moments.leverage,
    )
