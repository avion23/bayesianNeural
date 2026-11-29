"""Fully connected diagonal-PFP Bayesian neural model."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from .probability import (
    lognormal_aleatoric_moments,
    npn_moments,
    npn_offdiag_covariance,
)

LOG_VARIANCE_MIN = -6.0
LOG_VARIANCE_MAX = 4.0
LOG_VARIANCE_RANGE = LOG_VARIANCE_MAX - LOG_VARIANCE_MIN
_SIGMOID_SATURATION_LIMIT = 15.0
_INPUT_SOFT_CLIP = 10.0


@dataclass(frozen=True, slots=True)
class ClampStats:
    """Counts of numerical clamps/saturation during no-grad forward passes."""

    forward_calls: int
    elements_observed: int
    log_variance_max_clamp_count: int
    variance_floor_count: int

    @property
    def log_variance_max_clamp_fraction(self) -> float:
        if self.elements_observed == 0:
            return 0.0
        return self.log_variance_max_clamp_count / self.elements_observed

    @property
    def variance_floor_fraction(self) -> float:
        if self.elements_observed == 0:
            return 0.0
        return self.variance_floor_count / self.elements_observed


class BayesianLinear(nn.Module):
    """Factorized Gaussian linear layer with analytical output moments."""

    prior_std: torch.Tensor
    _bias_prior_var: torch.Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        prior_std: float,
        rho_init: float,
        std_floor: float = 1e-4,
        bias_prior_std: float | None = None,
        is_output: bool = False,
        prior_mean: torch.Tensor | None = None,
        prior_std_map: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("linear dimensions must be positive")
        if prior_std <= 0.0 or std_floor <= 0.0:
            raise ValueError("prior_std and std_floor must be positive")
        if bias_prior_std is not None and bias_prior_std <= 0.0:
            raise ValueError("bias_prior_std must be positive")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.std_floor = float(std_floor)
        self._explicit_bias_prior = bias_prior_std is not None
        self.bias_prior_std = (
            float(prior_std) if bias_prior_std is None else float(bias_prior_std)
        )
        self.is_output = bool(is_output)
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_rho = nn.Parameter(torch.empty(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_rho = nn.Parameter(torch.empty(out_features))
        self.register_buffer("prior_std", torch.tensor(float(prior_std)))
        self.register_buffer(
            "_bias_prior_var",
            torch.tensor(self.bias_prior_std * self.bias_prior_std),
            persistent=False,
        )
        self._eb_a0 = 2.0
        self._eb_b0 = (float(prior_std) ** 2) * (self._eb_a0 + 1.0)
        self._eb_alpha = 0.15
        self._eb_lambda_min = 1e-8
        self._eval_moment_cache: (
            tuple[tuple[int, int, int, int, torch.device], torch.Tensor, torch.Tensor, torch.Tensor]
            | None
        ) = None

        weight_shape = (out_features, in_features)
        if prior_mean is None:
            self.weight_prior_mean = None
        else:
            mean = torch.as_tensor(prior_mean, dtype=self.weight_mu.dtype)
            if tuple(mean.shape) != weight_shape:
                raise ValueError(
                    f"prior_mean must have shape {weight_shape}, "
                    f"got {tuple(mean.shape)}"
                )
            self.register_buffer("weight_prior_mean", mean.clone())
        if prior_std_map is None:
            self.weight_prior_std_map = None
        else:
            std_map = torch.as_tensor(prior_std_map, dtype=self.weight_mu.dtype)
            if tuple(std_map.shape) != weight_shape:
                raise ValueError(
                    f"prior_std_map must have shape {weight_shape}, "
                    f"got {tuple(std_map.shape)}"
                )
            if not torch.isfinite(std_map).all() or bool(torch.any(std_map <= 0.0)):
                raise ValueError("prior_std_map entries must be positive and finite")
            self.register_buffer("weight_prior_std_map", std_map.clone())
        self.reset_parameters(float(rho_init))

    def reset_parameters(self, rho_init: float = -4.0) -> None:
        fan_std = 1.0 / math.sqrt(self.in_features)
        if self.is_output:
            nn.init.normal_(self.weight_mu, 0.0, 0.05 * fan_std)
            nn.init.zeros_(self.bias_mu)
            if self.out_features >= 2:
                p0 = (0.0 - LOG_VARIANCE_MIN) / LOG_VARIANCE_RANGE
                self.bias_mu.data[1] = math.log(p0 / (1.0 - p0))
        else:
            nn.init.normal_(self.weight_mu, 0.0, fan_std)
            nn.init.uniform_(self.bias_mu, -1.0, 1.0)
        nn.init.constant_(self.weight_rho, rho_init)
        nn.init.constant_(self.bias_rho, rho_init)
        self._eval_moment_cache = None

    def train(self, mode: bool = True) -> "BayesianLinear":
        if mode:
            self._eval_moment_cache = None
        return super().train(mode)

    def posterior_std(self) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self.std_floor + F.softplus(self.weight_rho),
            self.std_floor + F.softplus(self.bias_rho),
        )

    def _moments_weights(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.training and not torch.is_grad_enabled():
            version_key = (
                self.weight_mu._version,
                self.weight_rho._version,
                self.bias_mu._version,
                self.bias_rho._version,
                self.weight_mu.device,
            )
            cached = self._eval_moment_cache
            if cached is not None and cached[0] == version_key:
                return cached[1], cached[2], cached[3]
            weight_std, bias_std = self.posterior_std()
            weight_variance = weight_std.square()
            bias_variance = bias_std.square()
            second_moment = self.weight_mu.square() + weight_variance
            self._eval_moment_cache = (
                version_key,
                weight_variance,
                bias_variance,
                second_moment,
            )
            return weight_variance, bias_variance, second_moment
        weight_std, bias_std = self.posterior_std()
        weight_variance = weight_std.square()
        bias_variance = bias_std.square()
        return weight_variance, bias_variance, self.weight_mu.square() + weight_variance

    def forward_moments(
        self,
        input_mean: torch.Tensor,
        input_variance: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Propagate independent Gaussian input coordinates analytically."""
        if input_mean.ndim != 2 or (
            input_variance is not None and input_variance.shape != input_mean.shape
        ):
            raise ValueError("linear moments require [batch, features] arrays")
        if input_mean.shape[-1] != self.in_features:
            raise ValueError("linear input width is incorrect")
        weight_variance, bias_variance, second_moment = self._moments_weights()
        output_mean = F.linear(input_mean, self.weight_mu, self.bias_mu)
        if input_variance is None:
            output_variance = F.linear(
                input_mean.square(), weight_variance, bias_variance
            )
        else:
            clamped_input_var = input_variance.clamp_min(0.0)
            output_variance = F.linear(
                clamped_input_var,
                second_moment,
                bias_variance,
            ) + F.linear(input_mean.square(), weight_variance)
        return output_mean, output_variance.clamp_min(0.0)

    def kl_divergence(self) -> torch.Tensor:
        """Analytical KL from the factorized posterior to the weight prior (zero host sync)."""
        weight_std, bias_std = self.posterior_std()
        weight_variance = weight_std.square()
        bias_variance = bias_std.square()
        prior_variance = self.prior_std.square()
        weight_prior_variance = (
            self.weight_prior_std_map.square()
            if self.weight_prior_std_map is not None
            else prior_variance
        )
        bias_prior_variance = (
            self._bias_prior_var if self._explicit_bias_prior else prior_variance
        )
        weight_mean = (
            self.weight_mu - self.weight_prior_mean
            if self.weight_prior_mean is not None
            else self.weight_mu
        )
        kl_weight = 0.5 * (
            torch.log(weight_prior_variance / weight_variance)
            + (weight_variance + weight_mean.square()) / weight_prior_variance
            - 1.0
        ).sum()
        kl_bias = 0.5 * (
            torch.log(bias_prior_variance / bias_variance)
            + (bias_variance + self.bias_mu.square()) / bias_prior_variance
            - 1.0
        ).sum()
        return kl_weight + kl_bias

    @torch.no_grad()
    def eb_update(self, beta: float = 1.0) -> float:
        """Closed-form damped Empirical-Bayes update of per-layer prior_std."""
        if self.weight_prior_std_map is not None:
            return float(self.prior_std.item())
        weight_std, bias_std = self.posterior_std()
        weight_diff = (
            self.weight_mu - self.weight_prior_mean
            if self.weight_prior_mean is not None
            else self.weight_mu
        )
        second_moment_sum = float(
            (weight_diff.square() + weight_std.square()).sum().item()
        )
        count = float(self.weight_mu.numel())
        if not self._explicit_bias_prior:
            second_moment_sum += float(
                (self.bias_mu.square() + bias_std.square()).sum().item()
            )
            count += float(self.bias_mu.numel())
        half_beta = 0.5 * max(float(beta), 0.0)
        lambda_hat = (self._eb_b0 + half_beta * second_moment_sum) / (
            self._eb_a0 + half_beta * count + 1.0
        )
        lambda_hat = max(lambda_hat, self._eb_lambda_min)
        lambda_old = float(self.prior_std.square().item())
        lambda_new = max(
            (1.0 - self._eb_alpha) * lambda_old + self._eb_alpha * lambda_hat,
            self._eb_lambda_min,
        )
        new_std = math.sqrt(lambda_new)
        self.prior_std.fill_(new_std)
        if not self._explicit_bias_prior:
            self.bias_prior_std = new_std
            self._bias_prior_var.fill_(lambda_new)
        return new_std

    def validate(self) -> None:
        if not torch.isfinite(self.prior_std).all() or bool(
            torch.any(self.prior_std <= 0.0)
        ):
            raise ValueError("Bayesian layer prior scale must be positive")
        for name in ("weight_prior_mean", "weight_prior_std_map"):
            value = getattr(self, name)
            if value is not None and not torch.isfinite(value).all():
                raise ValueError(f"non-finite Bayesian layer prior map: {name}")
        for name, value in self.named_parameters():
            if not torch.isfinite(value).all():
                raise ValueError(f"non-finite Bayesian layer parameter: {name}")
        weight_std, bias_std = self.posterior_std()
        if not torch.isfinite(weight_std).all() or not torch.isfinite(bias_std).all():
            raise ValueError("non-finite Bayesian layer posterior scale")
        if bool(torch.any(weight_std <= 0.0)) or bool(torch.any(bias_std <= 0.0)):
            raise ValueError("Bayesian layer posterior scales must be positive")


class NPNActivation(nn.Module):
    """Scalar Stein-Weierstrass activation f(x) = alpha*x + r - q*exp(-tau*x^2/2)."""

    def __init__(
        self,
        r: float = 1.0,
        q: float = 2.0,
        tau: float = 1.0,
        alpha: float = 0.0,
    ) -> None:
        super().__init__()
        if q <= 0.0 or tau <= 0.0:
            raise ValueError("q and tau must be positive")
        if not math.isfinite(alpha):
            raise ValueError("alpha must be finite")
        self.r = float(r)
        self.q = float(q)
        self.tau = float(tau)
        self.alpha = float(alpha)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        out = self.r - self.q * torch.exp(-self.tau * value.square() / 2.0)
        return out + self.alpha * value if self.alpha != 0.0 else out

    def forward_moments(
        self,
        mean: torch.Tensor,
        variance: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return npn_moments(
            mean,
            variance,
            r=self.r,
            q=self.q,
            tau=self.tau,
            alpha=self.alpha,
        )


@dataclass(frozen=True, slots=True)
class PrecomputedInputs:
    """Contiguous pre-transformed tensors for zero-redundancy epoch/eval loops."""

    flat_bounded: torch.Tensor
    summary_x: torch.Tensor | None
    vov_x: torch.Tensor | None
    skip_x: torch.Tensor | None

    def slice_batch(self, index: slice | torch.Tensor) -> "PrecomputedInputs":
        return PrecomputedInputs(
            flat_bounded=self.flat_bounded[index],
            summary_x=None if self.summary_x is None else self.summary_x[index],
            vov_x=None if self.vov_x is None else self.vov_x[index],
            skip_x=None if self.skip_x is None else self.skip_x[index],
        )


@dataclass(frozen=True, slots=True)
class ModelOutput:
    """Gaussian predictive moments in normalized target units."""

    mean: torch.Tensor
    aleatoric_variance: torch.Tensor
    epistemic_variance: torch.Tensor
    total_variance: torch.Tensor

    @property
    def location(self) -> torch.Tensor:
        return self.mean

    @property
    def total_std(self) -> torch.Tensor:
        return torch.sqrt(self.total_variance)


class BayesianReturnModel(nn.Module):
    """Analytical diagonal-PFP Bayesian neural network for volatility/return."""

    hidden_sizes: tuple[int, ...] = (64, 32)
    bnn_layers: nn.ModuleList
    summary_skip: BayesianLinear | None
    vov_head: BayesianLinear | None
    summary_mean: torch.Tensor
    summary_whiten: torch.Tensor
    architecture_version: torch.Tensor
    variance_skip_weight: nn.Parameter

    def __init__(
        self,
        window_size: int = 61,
        num_features: int = 6,
        *,
        prior_std: float = 0.1,
        rho_init: float = -4.0,
        std_floor: float = 1e-4,
        variance_floor: float = 1e-6,
        hidden_sizes: tuple[int, ...] = (64, 32),
        variance_skip: tuple[int, ...] = (),
        use_summary_skip: bool = True,
        stein_alpha: float = 0.10,
        input_leak: float = 0.05,
        concept_priors: dict[int, torch.Tensor] | None = None,
        concept_prior_stds: dict[int, torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        if window_size <= 0 or num_features <= 0:
            raise ValueError("window_size and num_features must be positive")
        if prior_std <= 0.0 or std_floor <= 0.0 or variance_floor <= 0.0:
            raise ValueError("prior_std, std_floor, and variance_floor must be positive")
        if not math.isfinite(stein_alpha) or stein_alpha < 0.0:
            raise ValueError("stein_alpha must be non-negative")
        if not math.isfinite(input_leak) or not 0.0 <= input_leak < 1.0:
            raise ValueError("input_leak must be in [0, 1)")
        if (
            not isinstance(hidden_sizes, (tuple, list))
            or len(hidden_sizes) < 1
            or any(
                isinstance(value, bool) or int(value) <= 0 for value in hidden_sizes
            )
        ):
            raise ValueError("hidden_sizes must contain one or more positive widths")
        self.window_size = int(window_size)
        self.num_features = int(num_features)
        self.hidden_sizes = tuple(int(width) for width in hidden_sizes)
        self.std_floor = float(std_floor)
        self.variance_floor = float(variance_floor)
        self.use_summary_skip = bool(use_summary_skip)
        self.stein_alpha = float(stein_alpha)
        self.input_leak = float(input_leak)
        skip_channels = tuple(int(channel) for channel in variance_skip)
        if len(set(skip_channels)) != len(skip_channels):
            raise ValueError("variance_skip channels must be unique")
        if any(channel < 0 or channel >= self.num_features for channel in skip_channels):
            raise ValueError(
                f"variance_skip channels must be in [0, {self.num_features})"
            )
        self.variance_skip_channels = skip_channels
        self._variance_skip_index = list(skip_channels)
        if skip_channels:
            self.variance_skip_weight = nn.Parameter(torch.zeros(len(skip_channels)))

        widths = (self.window_size * self.num_features, *self.hidden_sizes, 2)
        num_layers = len(widths) - 1
        for name, spec in (
            ("concept_priors", concept_priors),
            ("concept_prior_stds", concept_prior_stds),
        ):
            if spec is None:
                continue
            for index, value in spec.items():
                if isinstance(index, bool) or not isinstance(index, int):
                    raise ValueError(f"{name} layer index must be an int; got {index!r}")
                if index < 0 or index >= num_layers:
                    raise ValueError(
                        f"{name} layer index must be in 0..{num_layers - 1}; got {index!r}"
                    )
                expected = (widths[index + 1], widths[index])
                tensor = torch.as_tensor(value)
                if tuple(tensor.shape) != expected:
                    raise ValueError(
                        f"{name}[{index}] must have shape {expected}, "
                        f"got {tuple(tensor.shape)}"
                    )

        layers = []
        for index in range(num_layers):
            is_out = index == num_layers - 1
            layer_prior_std = (
                float(prior_std)
                if is_out
                else min(float(prior_std) * 2.0, 1.0 / math.sqrt(widths[index]))
            )
            layers.append(
                BayesianLinear(
                    widths[index],
                    widths[index + 1],
                    prior_std=layer_prior_std,
                    rho_init=rho_init,
                    std_floor=std_floor,
                    bias_prior_std=1.0,
                    is_output=is_out,
                    prior_mean=(
                        None
                        if concept_priors is None
                        else concept_priors.get(int(index))
                    ),
                    prior_std_map=(
                        None
                        if concept_prior_stds is None
                        else concept_prior_stds.get(int(index))
                    ),
                )
            )
        self.bnn_layers = nn.ModuleList(layers)
        if self.use_summary_skip:
            summary_dim = 3 * self.num_features
            summary_layer = BayesianLinear(
                summary_dim,
                2,
                prior_std=max(float(prior_std), 0.25),
                rho_init=rho_init,
                std_floor=std_floor,
                bias_prior_std=1.0,
                is_output=True,
            )
            with torch.no_grad():
                summary_layer.weight_mu.zero_()
                summary_layer.bias_mu.zero_()
            self.summary_skip = summary_layer
            self.register_buffer(
                "summary_mean", torch.zeros(summary_dim, dtype=torch.float32)
            )
            self.register_buffer(
                "summary_whiten", torch.eye(summary_dim, dtype=torch.float32)
            )
            dyn = min(self.num_features, 6)
            vov_dim = 2 * dyn + (3 if self.num_features > 6 else 0)
            vov_layer = BayesianLinear(
                vov_dim,
                1,
                prior_std=max(float(prior_std), 0.25),
                rho_init=rho_init,
                std_floor=std_floor,
                bias_prior_std=1.0,
                is_output=True,
            )
            with torch.no_grad():
                vov_layer.weight_mu.zero_()
                vov_layer.bias_mu.zero_()
            self.vov_head = vov_layer
        else:
            self.summary_skip = None
            self.vov_head = None

        self.activation = NPNActivation(alpha=self.stein_alpha)
        self.register_buffer("architecture_version", torch.tensor(2, dtype=torch.int64))
        self._clamp_forward_calls = 0
        self._clamp_elements_observed = 0
        self._clamp_device_counts: torch.Tensor | None = None

    @staticmethod
    def _summary_features(bounded_inputs: torch.Tensor) -> torch.Tensor:
        """Deterministic causal window summary: mean, log-RMS, and latest bar.

        Avoids scanning static broadcast channels across the 61-bar window when
        bar 0 and bar -1 match, keeping bit-compatible feature layout in O(1).
        """
        latest_bar = bounded_inputs[:, -1, :]
        num_feat = bounded_inputs.shape[-1]
        if num_feat > 6 and torch.equal(bounded_inputs[:, 0, 6:], latest_bar[:, 6:]):
            dyn = bounded_inputs[:, :, :6]
            static = latest_bar[:, 6:]
            window_mean = torch.cat((dyn.mean(dim=1), static), dim=-1)
            window_log_rms = torch.cat(
                (
                    0.5 * torch.log(dyn.square().mean(dim=1) + 1e-4),
                    0.5 * torch.log(static.square() + 1e-4),
                ),
                dim=-1,
            )
            return torch.cat((window_mean, window_log_rms, latest_bar), dim=-1)
        window_mean = bounded_inputs.mean(dim=1)
        window_log_rms = 0.5 * torch.log(bounded_inputs.square().mean(dim=1) + 1e-4)
        return torch.cat((window_mean, window_log_rms, latest_bar), dim=-1)

    def _vov_features(self, bounded_inputs: torch.Tensor) -> torch.Tensor:
        """Causal vol-of-vol, jump, and multi-scale dispersion features for variance head."""
        dyn = min(self.num_features, 6)
        bx = bounded_inputs[:, :, :dyn]
        abs_bx = bx.abs()
        msq = bx.square().mean(dim=1)
        vov = torch.log(
            (abs_bx - abs_bx.mean(dim=1, keepdim=True)).square().mean(dim=1) + 1e-4
        )
        max_jump = abs_bx.amax(dim=1) - torch.sqrt(msq + 1e-4)
        parts = [vov, max_jump]
        if self.num_features > 6:
            rv = bounded_inputs[:, -1, 6:]
            rv_dev = rv - rv.mean(dim=-1, keepdim=True)
            rv_std = torch.sqrt(rv_dev.square().mean(dim=-1, keepdim=True) + 1e-4)
            rv_slope = (rv[:, 0] - rv[:, -1]).abs().unsqueeze(-1)
            rv_max = rv_dev.abs().amax(dim=-1, keepdim=True)
            parts.extend([rv_std, rv_slope, rv_max])
        return torch.cat(parts, dim=-1)

    def _bound_inputs(self, typed_inputs: torch.Tensor) -> torch.Tensor:
        bounded = _INPUT_SOFT_CLIP * torch.tanh(typed_inputs / _INPUT_SOFT_CLIP)
        if self.input_leak > 0.0:
            bounded = bounded + self.input_leak * typed_inputs.clamp(-1.0e4, 1.0e4)
        return bounded

    @staticmethod
    def _skip_source(typed_inputs: torch.Tensor) -> torch.Tensor:
        """Unbounded, odd, globally monotone Johnson asinh transform for linear skip."""
        return _INPUT_SOFT_CLIP * torch.asinh(typed_inputs / _INPUT_SOFT_CLIP)

    @staticmethod
    def _summary_variance(
        typed_inputs: torch.Tensor,
        skip_inputs: torch.Tensor,
        typed_variance: torch.Tensor,
    ) -> torch.Tensor:
        """First-order delta-method variance of _summary_features for uncertain inputs."""
        asinh_deriv_sq = (
            1.0 + (typed_inputs / _INPUT_SOFT_CLIP).square()
        ).reciprocal()
        clamped_var = (typed_variance.clamp_min(0.0) * asinh_deriv_sq).clamp_min(0.0)
        w_inv = 1.0 / float(skip_inputs.shape[1])
        mean_var = clamped_var.mean(dim=1) * w_inv
        msq = skip_inputs.square().mean(dim=1) + 1e-4
        log_rms_var = (
            0.25 * w_inv * (skip_inputs.square() * clamped_var).mean(dim=1) / msq.square()
        )
        latest_var = clamped_var[:, -1, :]
        return torch.cat((mean_var, log_rms_var, latest_var), dim=-1)

    @torch.no_grad()
    def fit_summary_whitening(
        self, train_inputs: torch.Tensor, reg: float = 1e-3
    ) -> None:
        """Fit centered ZCA Mahalanobis whitening on training summary features."""
        if self.summary_skip is None or len(train_inputs) < 2:
            return
        first_layer = cast(BayesianLinear, self.bnn_layers[0])
        cpu_inputs = train_inputs.detach().to(device="cpu", dtype=torch.float32)
        summary = self._summary_features(self._skip_source(cpu_inputs)).to(
            dtype=torch.float64
        )
        s_mean = summary.mean(dim=0, keepdim=True)
        centered = summary - s_mean
        cov = (centered.T @ centered) / float(len(centered)) + reg * torch.eye(
            centered.shape[1], dtype=torch.float64
        )
        eigvals, eigvecs = torch.linalg.eigh(cov)
        whiten = (eigvecs @ torch.diag(eigvals.clamp_min(reg).rsqrt()) @ eigvecs.T).to(
            device=first_layer.weight_mu.device,
            dtype=first_layer.weight_mu.dtype,
        )
        self.summary_mean.copy_(
            s_mean.squeeze(0).to(
                device=first_layer.weight_mu.device,
                dtype=first_layer.weight_mu.dtype,
            )
        )
        self.summary_whiten.copy_(whiten)

    @torch.no_grad()
    def precompute_inputs(self, inputs: torch.Tensor) -> PrecomputedInputs:
        """Transform static dataset inputs once outside multi-epoch training loops."""
        if inputs.ndim != 3 or tuple(inputs.shape[1:]) != (
            self.window_size,
            self.num_features,
        ):
            raise ValueError(
                f"expected [batch, {self.window_size}, {self.num_features}], "
                f"got {tuple(inputs.shape)}"
            )
        first_layer = cast(BayesianLinear, self.bnn_layers[0])
        typed = inputs.to(
            device=first_layer.weight_mu.device,
            dtype=first_layer.weight_mu.dtype,
        )
        bounded = self._bound_inputs(typed)
        summary_raw = (
            self._summary_features(self._skip_source(typed)) - self.summary_mean
            if self.summary_skip is not None
            else None
        )
        vov_x = self._vov_features(bounded) if self.vov_head is not None else None
        skip_x = (
            typed[:, -1, self._variance_skip_index]
            if self._variance_skip_index
            else None
        )
        return PrecomputedInputs(
            bounded.flatten(1).contiguous(), summary_raw, vov_x, skip_x
        )

    def _moments_from_parts(
        self,
        flat_bounded: torch.Tensor,
        summary_raw: torch.Tensor | None,
        vov_x: torch.Tensor | None,
        skip_x: torch.Tensor | None,
        flat_input_variance: torch.Tensor | None = None,
        summary_raw_variance: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        value = flat_bounded
        variance: torch.Tensor | None = flat_input_variance
        last_idx = len(self.bnn_layers) - 1
        penultimate_idx = last_idx - 1
        offdiag_cov_h: torch.Tensor | None = None

        for index, module in enumerate(self.bnn_layers):
            layer = cast(BayesianLinear, module)
            prev_var = variance
            value, variance = layer.forward_moments(value, variance)
            if index < last_idx:
                if (
                    index == penultimate_idx
                    and prev_var is not None
                    and layer.out_features <= 128
                ):
                    w_mu = layer.weight_mu
                    scaled_v = prev_var.clamp_min(0.0).unsqueeze(1) * w_mu.unsqueeze(0)
                    cov_z = torch.matmul(scaled_v, w_mu.T)
                    offdiag_cov_h = npn_offdiag_covariance(
                        value,
                        variance,
                        cov_z,
                        q=self.activation.q,
                        tau=self.activation.tau,
                        alpha=self.activation.alpha,
                    )
                value, variance = self.activation.forward_moments(value, variance)
            elif offdiag_cov_h is not None:
                w_out = layer.weight_mu
                cw = torch.matmul(offdiag_cov_h, w_out.T)
                offdiag_out_var = (cw * w_out.T.unsqueeze(0)).sum(dim=1)
                variance = (variance + offdiag_out_var).clamp_min(0.0)
        assert variance is not None

        if self.summary_skip is not None and summary_raw is not None:
            summary_x = summary_raw @ self.summary_whiten
            summary_var = (
                None
                if summary_raw_variance is None
                else summary_raw_variance @ self.summary_whiten.square()
            )
            skip_mean, skip_var = self.summary_skip.forward_moments(
                summary_x, summary_var
            )
            value = value + skip_mean
            variance = variance + skip_var

        mean_col, var_col = value[:, 0], value[:, 1]
        epi_col, vvar_col = variance[:, 0], variance[:, 1]

        if self.vov_head is not None and vov_x is not None:
            vov_mean, vov_var = self.vov_head.forward_moments(vov_x, None)
            var_col = var_col + vov_mean.squeeze(-1)
            vvar_col = vvar_col + vov_var.squeeze(-1)

        if skip_x is not None:
            var_col = var_col + skip_x @ self.variance_skip_weight

        return torch.stack((mean_col, var_col), dim=-1), torch.stack(
            (epi_col, vvar_col), dim=-1
        )

    def _moments(
        self,
        inputs: torch.Tensor,
        input_variance: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if inputs.ndim != 3 or tuple(inputs.shape[1:]) != (
            self.window_size,
            self.num_features,
        ):
            raise ValueError(
                f"expected [batch, {self.window_size}, {self.num_features}], "
                f"got {tuple(inputs.shape)}"
            )
        if input_variance is not None and input_variance.shape != inputs.shape:
            raise ValueError(
                f"input_variance shape {tuple(input_variance.shape)} must match "
                f"inputs {tuple(inputs.shape)}"
            )
        first_layer = cast(BayesianLinear, self.bnn_layers[0])
        typed_inputs = inputs.to(
            device=first_layer.weight_mu.device,
            dtype=first_layer.weight_mu.dtype,
        )
        bounded_inputs = self._bound_inputs(typed_inputs)
        skip_inputs = (
            self._skip_source(typed_inputs) if self.summary_skip is not None else None
        )
        summary_raw = (
            self._summary_features(skip_inputs) - self.summary_mean
            if skip_inputs is not None
            else None
        )
        flat_var: torch.Tensor | None = None
        summary_var: torch.Tensor | None = None
        if input_variance is not None:
            typed_var = input_variance.to(
                device=first_layer.weight_mu.device,
                dtype=first_layer.weight_mu.dtype,
            )
            if not torch.isfinite(typed_var).all() or bool(torch.any(typed_var < 0.0)):
                raise ValueError("input_variance must be finite and non-negative")
            sech_sq = 1.0 - torch.tanh(typed_inputs / _INPUT_SOFT_CLIP).square()
            deriv = sech_sq + self.input_leak
            flat_var = (deriv.square() * typed_var).flatten(1)
            if skip_inputs is not None:
                summary_var = self._summary_variance(
                    typed_inputs, skip_inputs, typed_var
                )
        vov_x = self._vov_features(bounded_inputs) if self.vov_head is not None else None
        skip_x = (
            typed_inputs[:, -1, self._variance_skip_index]
            if self._variance_skip_index
            else None
        )
        return self._moments_from_parts(
            bounded_inputs.flatten(1),
            summary_raw,
            vov_x,
            skip_x,
            flat_var,
            summary_var,
        )

    def _head_from_moments(
        self, output_mean: torch.Tensor, output_variance: torch.Tensor
    ) -> ModelOutput:
        mean, raw_var_mean = output_mean.unbind(dim=-1)
        raw_epistemic = output_variance[:, 0]
        raw_var_variance = output_variance[:, 1]
        clamped_var_variance = raw_var_variance.clamp_min(0.0)

        aleatoric, _ = lognormal_aleatoric_moments(
            raw_var_mean,
            clamped_var_variance,
            log_min=LOG_VARIANCE_MIN,
            log_range=LOG_VARIANCE_RANGE,
            variance_floor=self.variance_floor,
        )
        epistemic = raw_epistemic.clamp_min(0.0)
        total = aleatoric + epistemic
        if not torch.is_grad_enabled():
            probit_arg = raw_var_mean * torch.rsqrt(
                1.0 + (math.pi / 8.0) * clamped_var_variance
            )
            self._record_clamp_stats(probit_arg, raw_var_variance, raw_epistemic)
        return ModelOutput(mean, aleatoric, epistemic, total)

    def forward_precomputed(self, precomputed: PrecomputedInputs) -> ModelOutput:
        output_mean, output_variance = self._moments_from_parts(
            precomputed.flat_bounded,
            precomputed.summary_x,
            precomputed.vov_x,
            precomputed.skip_x,
        )
        return self._head_from_moments(output_mean, output_variance)

    def forward(
        self,
        inputs: torch.Tensor,
        input_variance: torch.Tensor | None = None,
    ) -> ModelOutput:
        output_mean, output_variance = self._moments(inputs, input_variance)
        return self._head_from_moments(output_mean, output_variance)

    @torch.no_grad()
    def _record_clamp_stats(
        self,
        probit_arg: torch.Tensor,
        raw_var_variance: torch.Tensor,
        raw_epistemic: torch.Tensor,
    ) -> None:
        """Accumulate two-sided saturation and floor counts without host sync."""
        self._clamp_forward_calls += 1
        self._clamp_elements_observed += int(probit_arg.numel())
        sat_hits = (probit_arg.abs() > _SIGMOID_SATURATION_LIMIT).sum(dtype=torch.int64)
        floor_hits = (raw_var_variance < 0.0).sum(dtype=torch.int64) + (
            raw_epistemic < 0.0
        ).sum(dtype=torch.int64)
        pair = torch.stack((sat_hits, floor_hits))
        if (
            self._clamp_device_counts is None
            or self._clamp_device_counts.device != pair.device
        ):
            prior = (
                torch.zeros(2, dtype=torch.int64, device=pair.device)
                if self._clamp_device_counts is None
                else self._clamp_device_counts.to(pair.device)
            )
            self._clamp_device_counts = prior + pair
        else:
            self._clamp_device_counts.add_(pair)

    @property
    def clamp_stats(self) -> ClampStats:
        """Clamp-binding counts and fractions since the last reset."""
        if self._clamp_device_counts is None:
            max_hits, floor_hits = 0, 0
        else:
            cpu_counts = self._clamp_device_counts.cpu()
            max_hits = int(cpu_counts[0].item())
            floor_hits = int(cpu_counts[1].item())
        return ClampStats(
            forward_calls=self._clamp_forward_calls,
            elements_observed=self._clamp_elements_observed,
            log_variance_max_clamp_count=max_hits,
            variance_floor_count=floor_hits,
        )

    def reset_clamp_stats(self) -> None:
        """Zero the accumulated clamp counters."""
        self._clamp_forward_calls = 0
        self._clamp_elements_observed = 0
        self._clamp_device_counts = None

    @torch.no_grad()
    def predict(
        self,
        inputs: torch.Tensor,
        input_variance: torch.Tensor | None = None,
    ) -> ModelOutput:
        was_training = self.training
        self.eval()
        try:
            return self(inputs, input_variance=input_variance)
        finally:
            self.train(was_training)

    def _all_bayesian_layers(self) -> list[BayesianLinear]:
        layers = [cast(BayesianLinear, layer) for layer in self.bnn_layers]
        if self.summary_skip is not None:
            layers.append(self.summary_skip)
        if self.vov_head is not None:
            layers.append(self.vov_head)
        return layers

    def kl_divergence(self) -> torch.Tensor:
        return torch.stack(
            [layer.kl_divergence() for layer in self._all_bayesian_layers()]
        ).sum()

    @torch.no_grad()
    def eb_update(self, beta: float = 1.0) -> list[float]:
        """Update per-layer prior scales via damped Empirical Bayes."""
        return [layer.eb_update(beta) for layer in self._all_bayesian_layers()]

    def count_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def diagnostics(self) -> dict[str, float | int | str]:
        with torch.no_grad():
            layers = self._all_bayesian_layers()
            stds = [layer.posterior_std() for layer in layers]
            posterior_scales = torch.cat(
                [w.reshape(-1) for w, _ in stds] + [b.reshape(-1) for _, b in stds]
            )
            clamp = self.clamp_stats
            result: dict[str, float | int | str] = {
                "architecture": "diagonal_pfp_gaussian",
                "input_width": self.window_size * self.num_features,
                "hidden_sizes": ",".join(str(w) for w in self.hidden_sizes),
                "output_width": 2,
                "summary_skip": "on" if self.summary_skip is not None else "off",
                "variance_skip": (
                    ",".join(str(channel) for channel in self.variance_skip_channels)
                    or "off"
                ),
                "parameter_count": self.count_parameters(),
                "kl_divergence": float(self.kl_divergence().item()),
                "mean_posterior_std": float(posterior_scales.mean().item()),
                "clamp_forward_calls": clamp.forward_calls,
                "clamp_log_variance_max_count": clamp.log_variance_max_clamp_count,
                "clamp_log_variance_max_fraction": (
                    clamp.log_variance_max_clamp_fraction
                ),
                "clamp_variance_floor_count": clamp.variance_floor_count,
                "clamp_variance_floor_fraction": clamp.variance_floor_fraction,
            }
            for idx, width in enumerate(self.hidden_sizes, start=1):
                result[f"hidden_width_{idx}"] = width
            return result

    def validate(self) -> None:
        if int(self.architecture_version.item()) not in (1, 2):
            raise ValueError("unsupported model architecture version")
        expected = (self.window_size * self.num_features, *self.hidden_sizes, 2)
        if len(self.bnn_layers) != len(expected) - 1:
            raise ValueError("model layer count does not match hidden_sizes")
        actual = tuple(
            [cast(BayesianLinear, self.bnn_layers[0]).in_features]
            + [cast(BayesianLinear, layer).out_features for layer in self.bnn_layers]
        )
        if actual != expected:
            raise ValueError(f"model architecture is {actual}, expected {expected}")
        for layer in self._all_bayesian_layers():
            layer.validate()
        if self.summary_skip is not None:
            if not torch.isfinite(self.summary_mean).all():
                raise ValueError("non-finite summary_mean buffer")
            if not torch.isfinite(self.summary_whiten).all():
                raise ValueError("non-finite summary_whiten buffer")
        if self._variance_skip_index and not torch.isfinite(
            self.variance_skip_weight
        ).all():
            raise ValueError("non-finite variance_skip_weight parameter")


__all__ = [
    "BayesianLinear",
    "BayesianReturnModel",
    "ClampStats",
    "LOG_VARIANCE_MAX",
    "LOG_VARIANCE_MIN",
    "LOG_VARIANCE_RANGE",
    "ModelOutput",
    "NPNActivation",
]
