"""Fully connected diagonal-PFP Bayesian neural model."""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from .probability import (
    lognormal_aleatoric_moments,
    npn_moments,
    npn_moments_and_offdiag_utri,
)

LOG_VARIANCE_MIN = -6.0
LOG_VARIANCE_MAX = 4.0
LOG_VARIANCE_RANGE = LOG_VARIANCE_MAX - LOG_VARIANCE_MIN
_SIGMOID_SATURATION_LIMIT = 15.0
_INPUT_SOFT_CLIP = 10.0
_INPUT_LEAK_CLIP = 1.0e4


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
    _inv_prior_var: torch.Tensor
    _log_prior_var: torch.Tensor
    _inv_bias_prior_var: torch.Tensor
    _log_bias_prior_var: torch.Tensor
    weight_prior_mean: torch.Tensor | None
    weight_prior_std_map: torch.Tensor | None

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
        self.bias_prior_std = float(prior_std) if bias_prior_std is None else float(bias_prior_std)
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
            tuple[
                tuple[int, int, int, int, torch.device],
                torch.Tensor,
                torch.Tensor,
                torch.Tensor | None,
            ]
            | None
        ) = None
        self._eval_p_cache: tuple[tuple[int, torch.device, int], torch.Tensor] | None = None
        self._eval_w_out_cache: tuple[tuple[int, torch.device, int], torch.Tensor] | None = None
        self._step_moments: (
            tuple[
                tuple[int, int],
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
            ]
            | None
        ) = None

        weight_shape = (out_features, in_features)
        if prior_mean is None:
            self.weight_prior_mean = None
        else:
            mean = torch.as_tensor(prior_mean, dtype=self.weight_mu.dtype)
            if tuple(mean.shape) != weight_shape:
                raise ValueError(
                    f"prior_mean must have shape {weight_shape}, got {tuple(mean.shape)}"
                )
            self.register_buffer("weight_prior_mean", mean.clone())
        if prior_std_map is None:
            self.weight_prior_std_map = None
            inv_pw = torch.tensor(1.0 / (float(prior_std) ** 2))
            log_pw = torch.tensor(2.0 * math.log(float(prior_std)))
        else:
            std_map = torch.as_tensor(prior_std_map, dtype=self.weight_mu.dtype)
            if tuple(std_map.shape) != weight_shape:
                raise ValueError(
                    f"prior_std_map must have shape {weight_shape}, got {tuple(std_map.shape)}"
                )
            if not torch.isfinite(std_map).all() or bool(torch.any(std_map <= 0.0)):
                raise ValueError("prior_std_map entries must be positive and finite")
            self.register_buffer("weight_prior_std_map", std_map.clone())
            inv_pw = std_map.square().reciprocal()
            log_pw = 2.0 * torch.log(std_map)

        self.register_buffer("_inv_prior_var", inv_pw, persistent=False)
        self.register_buffer("_log_prior_var", log_pw, persistent=False)
        self.register_buffer(
            "_inv_bias_prior_var",
            torch.tensor(1.0 / (self.bias_prior_std * self.bias_prior_std)),
            persistent=False,
        )
        self.register_buffer(
            "_log_bias_prior_var",
            torch.tensor(2.0 * math.log(self.bias_prior_std)),
            persistent=False,
        )
        self.register_load_state_dict_post_hook(self._post_load_state_dict)
        self.reset_parameters(float(rho_init))

    def _clear_caches(self) -> None:
        self._eval_moment_cache = None
        self._eval_p_cache = None
        self._eval_w_out_cache = None
        self._step_moments = None

    @torch.no_grad()
    def _sync_prior_buffers(self) -> None:
        if self.weight_prior_std_map is not None:
            pw_var = self.weight_prior_std_map.square()
            self._inv_prior_var.copy_(pw_var.reciprocal())
            self._log_prior_var.copy_(torch.log(pw_var))
        else:
            pw_var = self.prior_std.square()
            self._inv_prior_var.copy_(pw_var.reciprocal())
            self._log_prior_var.copy_(torch.log(pw_var))
        if not self._explicit_bias_prior:
            self.bias_prior_std = float(self.prior_std.item())
            self._bias_prior_var.fill_(self.bias_prior_std * self.bias_prior_std)
        self._inv_bias_prior_var.copy_(self._bias_prior_var.reciprocal())
        self._log_bias_prior_var.copy_(torch.log(self._bias_prior_var))

    @staticmethod
    def _post_load_state_dict(module: nn.Module, incompatible_keys: object) -> None:
        del incompatible_keys
        layer = cast(BayesianLinear, module)
        layer._sync_prior_buffers()
        layer._clear_caches()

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
        self._clear_caches()

    def train(self, mode: bool = True) -> BayesianLinear:
        if mode:
            self._eval_moment_cache = None
            self._eval_p_cache = None
            self._eval_w_out_cache = None
        else:
            self._step_moments = None
        return super().train(mode)

    def posterior_std(self) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self.std_floor + F.softplus(self.weight_rho),
            self.std_floor + F.softplus(self.bias_rho),
        )

    def _moments_weights(
        self, *, need_second_moment: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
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
                if not need_second_moment or cached[3] is not None:
                    return cached[1], cached[2], cached[3]
                second_moment = self.weight_mu.square() + cached[1]
                self._eval_moment_cache = (version_key, cached[1], cached[2], second_moment)
                return cached[1], cached[2], second_moment
            weight_std, bias_std = self.posterior_std()
            weight_variance = weight_std.square()
            bias_variance = bias_std.square()
            second_moment = (
                self.weight_mu.square() + weight_variance if need_second_moment else None
            )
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
        if self.training and torch.is_grad_enabled():
            self._step_moments = (
                (self.weight_rho._version, self.bias_rho._version),
                weight_std,
                bias_std,
                weight_variance,
                bias_variance,
            )
        second_moment = self.weight_mu.square() + weight_variance if need_second_moment else None
        return weight_variance, bias_variance, second_moment

    def _eval_p_utri(self, idx_i: torch.Tensor, idx_j: torch.Tensor) -> torch.Tensor:
        if not self.training and not torch.is_grad_enabled():
            key = (self.weight_mu._version, self.weight_mu.device, int(idx_i.shape[0]))
            cached = self._eval_p_cache
            if cached is not None and cached[0] == key:
                return cached[1]
            p_utri = self.weight_mu[idx_i] * self.weight_mu[idx_j]
            self._eval_p_cache = (key, p_utri)
            return p_utri
        return self.weight_mu[idx_i] * self.weight_mu[idx_j]

    def _eval_w_out_utri(self, idx_i: torch.Tensor, idx_j: torch.Tensor) -> torch.Tensor:
        if not self.training and not torch.is_grad_enabled():
            key = (self.weight_mu._version, self.weight_mu.device, int(idx_i.shape[0]))
            cached = self._eval_w_out_cache
            if cached is not None and cached[0] == key:
                return cached[1]
            w_utri = self.weight_mu[:, idx_i] * self.weight_mu[:, idx_j]
            self._eval_w_out_cache = (key, w_utri)
            return w_utri
        return self.weight_mu[:, idx_i] * self.weight_mu[:, idx_j]

    def forward_moments(
        self,
        input_mean: torch.Tensor,
        input_variance: torch.Tensor | None = None,
        *,
        input_sq: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Propagate independent Gaussian input coordinates analytically."""
        if input_mean.ndim != 2 or (
            input_variance is not None and input_variance.shape != input_mean.shape
        ):
            raise ValueError("linear moments require [batch, features] arrays")
        if input_mean.shape[-1] != self.in_features:
            raise ValueError("linear input width is incorrect")
        need_second = input_variance is not None
        weight_variance, bias_variance, second_moment = self._moments_weights(
            need_second_moment=need_second
        )
        output_mean = F.linear(input_mean, self.weight_mu, self.bias_mu)
        sq = input_sq if input_sq is not None else input_mean.square()
        if input_variance is None:
            output_variance = F.linear(sq, weight_variance, bias_variance)
        else:
            assert second_moment is not None
            clamped_input_var = input_variance.clamp_min(0.0)
            output_variance = F.linear(
                clamped_input_var,
                second_moment,
                bias_variance,
            ) + F.linear(sq, weight_variance)
        return output_mean, output_variance.clamp_min(0.0)

    def kl_divergence(self) -> torch.Tensor:
        """Analytical KL from the factorized posterior to the weight prior (zero host sync)."""
        cached = self._step_moments
        self._step_moments = None
        if (
            cached is not None
            and self.training
            and torch.is_grad_enabled()
            and cached[0] == (self.weight_rho._version, self.bias_rho._version)
        ):
            _, weight_std, bias_std, weight_variance, bias_variance = cached
        else:
            weight_std, bias_std = self.posterior_std()
            weight_variance = weight_std.square()
            bias_variance = bias_std.square()

        weight_mean = (
            self.weight_mu - self.weight_prior_mean
            if self.weight_prior_mean is not None
            else self.weight_mu
        )
        kl_weight = (
            0.5
            * (
                self._log_prior_var
                - 2.0 * torch.log(weight_std)
                + (weight_variance + weight_mean.square()) * self._inv_prior_var
                - 1.0
            ).sum()
        )
        kl_bias = (
            0.5
            * (
                self._log_bias_prior_var
                - 2.0 * torch.log(bias_std)
                + (bias_variance + self.bias_mu.square()) * self._inv_bias_prior_var
                - 1.0
            ).sum()
        )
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
        second_moment_sum = float((weight_diff.square() + weight_std.square()).sum().item())
        count = float(self.weight_mu.numel())
        if not self._explicit_bias_prior:
            second_moment_sum += float((self.bias_mu.square() + bias_std.square()).sum().item())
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
        self._sync_prior_buffers()
        return new_std

    def validate(self) -> None:
        if not torch.isfinite(self.prior_std).all() or bool(torch.any(self.prior_std <= 0.0)):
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
    flat_bounded_sq: torch.Tensor | None = None
    summary_x: torch.Tensor | None = None
    summary_x_sq: torch.Tensor | None = None
    vov_x: torch.Tensor | None = None
    vov_x_sq: torch.Tensor | None = None

    def slice_batch(self, index: slice | torch.Tensor) -> PrecomputedInputs:
        return PrecomputedInputs(
            flat_bounded=self.flat_bounded[index],
            flat_bounded_sq=None if self.flat_bounded_sq is None else self.flat_bounded_sq[index],
            summary_x=None if self.summary_x is None else self.summary_x[index],
            summary_x_sq=None if self.summary_x_sq is None else self.summary_x_sq[index],
            vov_x=None if self.vov_x is None else self.vov_x[index],
            vov_x_sq=None if self.vov_x_sq is None else self.vov_x_sq[index],
        )

    def permute(self, permutation: torch.Tensor) -> PrecomputedInputs:
        return PrecomputedInputs(
            flat_bounded=self.flat_bounded.index_select(0, permutation).contiguous(),
            flat_bounded_sq=(
                None
                if self.flat_bounded_sq is None
                else self.flat_bounded_sq.index_select(0, permutation).contiguous()
            ),
            summary_x=(
                None
                if self.summary_x is None
                else self.summary_x.index_select(0, permutation).contiguous()
            ),
            summary_x_sq=(
                None
                if self.summary_x_sq is None
                else self.summary_x_sq.index_select(0, permutation).contiguous()
            ),
            vov_x=(
                None if self.vov_x is None else self.vov_x.index_select(0, permutation).contiguous()
            ),
            vov_x_sq=(
                None
                if self.vov_x_sq is None
                else self.vov_x_sq.index_select(0, permutation).contiguous()
            ),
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
    _utri_idx_i: torch.Tensor | None
    _utri_idx_j: torch.Tensor | None

    def __init__(
        self,
        window_size: int = 61,
        num_features: int = 6,
        *,
        num_static_features: int = 0,
        num_rv_static_features: int | None = None,
        prior_std: float = 0.1,
        rho_init: float = -4.0,
        std_floor: float = 1e-4,
        variance_floor: float = 1e-6,
        hidden_sizes: tuple[int, ...] = (64, 32),
        use_summary_skip: bool = True,
        stein_alpha: float = 0.10,
        input_leak: float = 0.05,
        track_clamp_stats: bool = False,
        concept_priors: dict[int, torch.Tensor] | None = None,
        concept_prior_stds: dict[int, torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        if window_size <= 0 or num_features <= 0:
            raise ValueError("window_size and num_features must be positive")
        if num_static_features < 0:
            raise ValueError("num_static_features must be non-negative")
        if prior_std <= 0.0 or std_floor <= 0.0 or variance_floor <= 0.0:
            raise ValueError("prior_std, std_floor, and variance_floor must be positive")
        if not math.isfinite(stein_alpha) or stein_alpha < 0.0:
            raise ValueError("stein_alpha must be non-negative")
        if not math.isfinite(input_leak) or not 0.0 <= input_leak < 1.0:
            raise ValueError("input_leak must be in [0, 1)")
        if (
            not isinstance(hidden_sizes, (tuple, list))
            or len(hidden_sizes) < 1
            or any(isinstance(value, bool) or int(value) <= 0 for value in hidden_sizes)
        ):
            raise ValueError("hidden_sizes must contain one or more positive widths")
        self.window_size = int(window_size)
        self.num_features = int(num_features)
        self.num_static_features = int(num_static_features)
        if num_rv_static_features is None:
            rv_count = self.num_static_features
        else:
            if isinstance(num_rv_static_features, bool):
                raise ValueError("num_rv_static_features must be an integer or None")
            try:
                rv_count = int(operator.index(num_rv_static_features))
            except TypeError as exc:
                raise ValueError("num_rv_static_features must be an integer or None") from exc
            if not 0 <= rv_count <= self.num_static_features:
                raise ValueError(
                    f"num_rv_static_features ({rv_count}) must be in [0, {self.num_static_features}]"
                )
        self.num_rv_static_features = rv_count
        self.hidden_sizes = tuple(int(width) for width in hidden_sizes)
        self.std_floor = float(std_floor)
        self.variance_floor = float(variance_floor)
        self.use_summary_skip = bool(use_summary_skip)
        self.stein_alpha = float(stein_alpha)
        self.input_leak = float(input_leak)
        self.track_clamp_stats = bool(track_clamp_stats)

        layer0_width = self.window_size * self.num_features + self.num_static_features
        widths = (layer0_width, *self.hidden_sizes, 2)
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
                        f"{name}[{index}] must have shape {expected}, got {tuple(tensor.shape)}"
                    )

        effective_width0 = self.window_size * (self.num_features + self.num_static_features)
        layers = []
        for index in range(num_layers):
            is_out = index == num_layers - 1
            prior_fan_in = effective_width0 if index == 0 else widths[index]
            layer_prior_std = (
                float(prior_std)
                if is_out
                else min(float(prior_std) * 2.0, 1.0 / math.sqrt(prior_fan_in))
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
                    prior_mean=(None if concept_priors is None else concept_priors.get(int(index))),
                    prior_std_map=(
                        None if concept_prior_stds is None else concept_prior_stds.get(int(index))
                    ),
                )
            )
        self.bnn_layers = nn.ModuleList(layers)

        pen_width = widths[-2]
        if 1 < pen_width <= 128:
            tri_idx = torch.triu_indices(pen_width, pen_width, offset=1)
            self.register_buffer("_utri_idx_i", tri_idx[0], persistent=False)
            self.register_buffer("_utri_idx_j", tri_idx[1], persistent=False)
        else:
            self._utri_idx_i = None
            self._utri_idx_j = None

        if self.use_summary_skip:
            summary_dim = 3 * self.num_features + 2 * self.num_static_features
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
            self.register_buffer("summary_mean", torch.zeros(summary_dim, dtype=torch.float32))
            self.register_buffer("summary_whiten", torch.eye(summary_dim, dtype=torch.float32))
            vov_dim = 2 * self.num_features + (3 if self.num_rv_static_features > 0 else 0)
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
        self.register_buffer("architecture_version", torch.tensor(3, dtype=torch.int64))
        self._clamp_forward_calls = 0
        self._clamp_elements_observed = 0
        self._clamp_device_counts: torch.Tensor | None = None

    @staticmethod
    def _summary_features(
        win_skip: torch.Tensor,
        static_skip: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Causal window + static summary: [win_mean, win_log_rms, win_latest, static_val, static_log_rms]."""
        win_mean = win_skip.mean(dim=1)
        win_log_rms = 0.5 * torch.log(win_skip.square().mean(dim=1) + 1e-4)
        win_latest = win_skip[:, -1, :]
        if static_skip is not None and static_skip.shape[-1] > 0:
            static_log_rms = 0.5 * torch.log(static_skip.square() + 1e-4)
            return torch.cat(
                (win_mean, win_log_rms, win_latest, static_skip, static_log_rms),
                dim=-1,
            )
        return torch.cat((win_mean, win_log_rms, win_latest), dim=-1)

    def _vov_features(
        self,
        bounded_win: torch.Tensor,
        bounded_static: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Causal vol-of-vol, jump, and multi-scale dispersion features for variance head."""
        abs_bx = bounded_win.abs()
        msq = bounded_win.square().mean(dim=1)
        vov = torch.log((abs_bx - abs_bx.mean(dim=1, keepdim=True)).square().mean(dim=1) + 1e-4)
        max_jump = abs_bx.amax(dim=1) - torch.sqrt(msq + 1e-4)
        if self.num_rv_static_features > 0:
            assert bounded_static is not None
            rv_static = bounded_static[:, : self.num_rv_static_features]
            rv_dev = rv_static - rv_static.mean(dim=-1, keepdim=True)
            rv_std = torch.sqrt(rv_dev.square().mean(dim=-1, keepdim=True) + 1e-4)
            rv_slope = (rv_static[:, 0] - rv_static[:, -1]).abs().unsqueeze(-1)
            rv_max = rv_dev.abs().amax(dim=-1, keepdim=True)
            return torch.cat((vov, max_jump, rv_std, rv_slope, rv_max), dim=-1)
        return torch.cat((vov, max_jump), dim=-1)

    def _bound_inputs(self, typed_inputs: torch.Tensor) -> torch.Tensor:
        """Apply bounded transform b(x) = 10*tanh(x/10) + ell*clip(x, -1e4, 1e4).

        Saturation of clip(x, -1e4, 1e4) gives a hard trunk input bound
        |b(x)| <= 10 + 1e4 * ell (510.0 for default ell = 0.05).
        """
        bounded = _INPUT_SOFT_CLIP * torch.tanh(typed_inputs / _INPUT_SOFT_CLIP)
        if self.input_leak > 0.0:
            bounded = bounded + self.input_leak * typed_inputs.clamp(
                -_INPUT_LEAK_CLIP, _INPUT_LEAK_CLIP
            )
        return bounded

    def _bound_inputs_with_deriv(
        self, typed_inputs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute b(x) and exact derivative b'(x) = sech^2(x/10) + ell * 1_{|x| < 1e4}."""
        tanh_x = torch.tanh(typed_inputs / _INPUT_SOFT_CLIP)
        bounded = _INPUT_SOFT_CLIP * tanh_x
        deriv = 1.0 - tanh_x.square()
        if self.input_leak > 0.0:
            bounded = bounded + self.input_leak * typed_inputs.clamp(
                -_INPUT_LEAK_CLIP, _INPUT_LEAK_CLIP
            )
            active = (typed_inputs.abs() < _INPUT_LEAK_CLIP).to(dtype=typed_inputs.dtype)
            deriv = deriv + self.input_leak * active
        return bounded, deriv

    @staticmethod
    def _skip_source(typed_inputs: torch.Tensor) -> torch.Tensor:
        """Unbounded, odd, globally monotone Johnson asinh transform for linear skip."""
        return _INPUT_SOFT_CLIP * torch.asinh(typed_inputs / _INPUT_SOFT_CLIP)

    def _composite_input_variance(
        self,
        typed_win: torch.Tensor,
        win_deriv: torch.Tensor,
        flat_bounded: torch.Tensor,
        win_skip: torch.Tensor,
        bounded_win: torch.Tensor,
        typed_win_var: torch.Tensor | None,
        *,
        typed_static: torch.Tensor | None = None,
        static_deriv: torch.Tensor | None = None,
        static_skip: torch.Tensor | None = None,
        bounded_static: torch.Tensor | None = None,
        typed_static_var: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """First-order composite Jacobian delta-method variance Sigma_out = J D J^T.

        Propagates raw per-coordinate input variances jointly across the
        posterior-mean trunk, summary_skip, and vov_head branches so shared raw
        dependencies cancel exactly instead of double-counting marginal variances.
        """
        batch = typed_win.shape[0]
        device = typed_win.device
        dtype = typed_win.dtype
        d_feat = self.num_features

        act_derivs: list[torch.Tensor] = []
        h = flat_bounded
        last_idx = len(self.bnn_layers) - 1
        for index, module in enumerate(self.bnn_layers):
            layer = cast(BayesianLinear, module)
            z = F.linear(h, layer.weight_mu, layer.bias_mu)
            if index < last_idx:
                exp_term = torch.exp(-0.5 * self.activation.tau * z.square())
                h = self.activation.r - self.activation.q * exp_term
                d_act = self.activation.q * self.activation.tau * z * exp_term
                if self.activation.alpha != 0.0:
                    h = h + self.activation.alpha * z
                    d_act = d_act + self.activation.alpha
                act_derivs.append(d_act)

        out_layer = cast(BayesianLinear, self.bnn_layers[last_idx])
        g_trunk = out_layer.weight_mu.unsqueeze(0).expand(batch, -1, -1)
        for index in range(last_idx - 1, -1, -1):
            layer = cast(BayesianLinear, self.bnn_layers[index])
            g_trunk = torch.matmul(g_trunk * act_derivs[index].unsqueeze(1), layer.weight_mu)

        win_dim = self.window_size * d_feat
        g_win = g_trunk[:, :, :win_dim].reshape(
            batch, 2, self.window_size, d_feat
        ) * win_deriv.unsqueeze(1)
        g_stat: torch.Tensor | None = None
        if self.num_static_features > 0:
            assert static_deriv is not None
            g_stat = g_trunk[:, :, win_dim:] * static_deriv.unsqueeze(1)

        inv_w = 1.0 / float(self.window_size)
        skip_var_out: torch.Tensor | None = None
        if self.summary_skip is not None:
            g_raw = self.summary_skip.weight_mu @ self.summary_whiten.T
            win_msq = win_skip.square().mean(dim=1, keepdim=True) + 1e-4
            win_skip_deriv = torch.rsqrt(1.0 + (typed_win / _INPUT_SOFT_CLIP).square())
            k_mean_w = win_skip_deriv * inv_w
            k_lrms_w = (win_skip * (inv_w / win_msq)) * win_skip_deriv
            g_win_skip = g_raw[:, :d_feat].view(1, 2, 1, d_feat) * k_mean_w.unsqueeze(1) + g_raw[
                :, d_feat : 2 * d_feat
            ].view(1, 2, 1, d_feat) * k_lrms_w.unsqueeze(1)
            latest_w = g_raw[:, 2 * d_feat : 3 * d_feat].view(1, 2, 1, d_feat)
            if self.window_size > 1:
                latest_w = F.pad(latest_w, (0, 0, self.window_size - 1, 0))
            g_win = g_win + g_win_skip + latest_w * win_skip_deriv.unsqueeze(1)

            skip_w_std, _ = self.summary_skip.posterior_std()
            skip_w_var = skip_w_std.square()
            sum_var = torch.zeros((batch, self.summary_whiten.shape[1]), device=device, dtype=dtype)
            if typed_win_var is not None:
                k_lat_w = torch.zeros_like(k_mean_w)
                k_lat_w[:, -1, :] = win_skip_deriv[:, -1, :]
                a00 = (typed_win_var * k_mean_w * k_mean_w).sum(dim=1)
                a11 = (typed_win_var * k_lrms_w * k_lrms_w).sum(dim=1)
                a22 = (typed_win_var * k_lat_w * k_lat_w).sum(dim=1)
                a01 = (typed_win_var * k_mean_w * k_lrms_w).sum(dim=1)
                a02 = (typed_win_var * k_mean_w * k_lat_w).sum(dim=1)
                a12 = (typed_win_var * k_lrms_w * k_lat_w).sum(dim=1)
                w0 = self.summary_whiten[:d_feat]
                w1 = self.summary_whiten[d_feat : 2 * d_feat]
                w2 = self.summary_whiten[2 * d_feat : 3 * d_feat]
                sum_var = (
                    sum_var
                    + a00 @ (w0 * w0)
                    + a11 @ (w1 * w1)
                    + a22 @ (w2 * w2)
                    + 2.0 * (a01 @ (w0 * w1) + a02 @ (w0 * w2) + a12 @ (w1 * w2))
                )

            if self.num_static_features > 0:
                assert typed_static is not None and static_skip is not None and g_stat is not None
                s_feat = self.num_static_features
                off = 3 * d_feat
                stat_msq = static_skip.square() + 1e-4
                stat_skip_deriv = torch.rsqrt(1.0 + (typed_static / _INPUT_SOFT_CLIP).square())
                k_s0 = stat_skip_deriv
                k_s1 = (static_skip / stat_msq) * stat_skip_deriv
                g_stat_skip = g_raw[:, off : off + s_feat].unsqueeze(0) * k_s0.unsqueeze(1) + g_raw[
                    :, off + s_feat : off + 2 * s_feat
                ].unsqueeze(0) * k_s1.unsqueeze(1)
                g_stat = g_stat + g_stat_skip
                if typed_static_var is not None:
                    b00 = typed_static_var * k_s0 * k_s0
                    b11 = typed_static_var * k_s1 * k_s1
                    b01 = typed_static_var * k_s0 * k_s1
                    ws0 = self.summary_whiten[off : off + s_feat]
                    ws1 = self.summary_whiten[off + s_feat : off + 2 * s_feat]
                    sum_var = (
                        sum_var + b00 @ (ws0 * ws0) + b11 @ (ws1 * ws1) + 2.0 * (b01 @ (ws0 * ws1))
                    )
            skip_var_out = torch.matmul(sum_var.clamp_min(0.0), skip_w_var.T)

        vov_var_out: torch.Tensor | None = None
        if self.vov_head is not None:
            w_vov = self.vov_head.weight_mu.squeeze(0)
            vov_w_std, _ = self.vov_head.posterior_std()
            vov_w_var = vov_w_std.squeeze(0).square()
            abs_bx = bounded_win.abs()
            sign_bx = bounded_win.sign()
            dev = abs_bx - abs_bx.mean(dim=1, keepdim=True)
            var_abs = dev.square().mean(dim=1, keepdim=True) + 1e-4
            rms = torch.sqrt(bounded_win.square().mean(dim=1, keepdim=True) + 1e-4)
            max_abs = abs_bx.amax(dim=1, keepdim=True)
            is_max = (abs_bx == max_abs).to(dtype=dtype)
            amax_mask = is_max / is_max.sum(dim=1, keepdim=True).clamp_min(1.0)
            j_vov0 = (2.0 * dev * (inv_w / var_abs)) * sign_bx * win_deriv
            j_vov1 = (amax_mask * sign_bx - bounded_win * (inv_w / rms)) * win_deriv
            g_vov_win = (
                w_vov[:d_feat].view(1, 1, d_feat) * j_vov0
                + w_vov[d_feat : 2 * d_feat].view(1, 1, d_feat) * j_vov1
            )
            g_win = torch.stack((g_win[:, 0], g_win[:, 1] + g_vov_win), dim=1)
            vov_var_acc = torch.zeros(batch, device=device, dtype=dtype)
            if typed_win_var is not None:
                v0_var = (j_vov0.square() * typed_win_var).sum(dim=1)
                v1_var = (j_vov1.square() * typed_win_var).sum(dim=1)
                vov_var_acc = (
                    vov_var_acc
                    + torch.matmul(v0_var, vov_w_var[:d_feat])
                    + torch.matmul(v1_var, vov_w_var[d_feat : 2 * d_feat])
                )

            if self.num_rv_static_features > 0:
                assert (
                    bounded_static is not None and static_deriv is not None and g_stat is not None
                )
                r_cnt = self.num_rv_static_features
                rv_static = bounded_static[:, :r_cnt]
                inv_rv = 1.0 / float(r_cnt)
                rv_dev = rv_static - rv_static.mean(dim=-1, keepdim=True)
                rv_std = torch.sqrt(rv_dev.square().mean(dim=-1, keepdim=True) + 1e-4)
                abs_rv_dev = rv_dev.abs()
                rv_max_val = abs_rv_dev.amax(dim=-1, keepdim=True)
                is_rv_max = (abs_rv_dev == rv_max_val).to(dtype=dtype)
                rv_max_mask = is_rv_max / is_rv_max.sum(dim=-1, keepdim=True).clamp_min(1.0)
                u_rv = rv_max_mask * rv_dev.sign()
                d_rv_max = u_rv - u_rv.mean(dim=-1, keepdim=True)

                j_rv_std = (rv_dev * (inv_rv / rv_std)) * static_deriv[:, :r_cnt]
                j_rv_max = d_rv_max * static_deriv[:, :r_cnt]
                g_rv_raw = w_vov[2 * d_feat] * j_rv_std + w_vov[2 * d_feat + 2] * j_rv_max
                j_rv_slope: torch.Tensor | None = None
                if r_cnt > 1:
                    s_sgn = (rv_static[:, 0] - rv_static[:, -1]).sign().unsqueeze(-1)
                    if r_cnt == 2:
                        slope_unit = torch.cat((s_sgn, -s_sgn), dim=-1)
                    else:
                        slope_unit = torch.cat(
                            (
                                s_sgn,
                                torch.zeros((batch, r_cnt - 2), device=device, dtype=dtype),
                                -s_sgn,
                            ),
                            dim=-1,
                        )
                    j_rv_slope = slope_unit * static_deriv[:, :r_cnt]
                    g_rv_raw = g_rv_raw + w_vov[2 * d_feat + 1] * j_rv_slope
                g_vov_stat = (
                    F.pad(g_rv_raw, (0, self.num_static_features - r_cnt))
                    if r_cnt < self.num_static_features
                    else g_rv_raw
                )
                g_stat = torch.stack((g_stat[:, 0], g_stat[:, 1] + g_vov_stat), dim=1)
                if typed_static_var is not None:
                    sv_r = typed_static_var[:, :r_cnt]
                    vov_var_acc = (
                        vov_var_acc
                        + vov_w_var[2 * d_feat] * (j_rv_std.square() * sv_r).sum(dim=1)
                        + vov_w_var[2 * d_feat + 2] * (j_rv_max.square() * sv_r).sum(dim=1)
                    )
                    if j_rv_slope is not None:
                        vov_var_acc = vov_var_acc + vov_w_var[2 * d_feat + 1] * (
                            j_rv_slope.square() * sv_r
                        ).sum(dim=1)
            vov_var_out = vov_var_acc

        out_var = torch.zeros((batch, 2), device=device, dtype=dtype)
        if typed_win_var is not None:
            out_var = out_var + (g_win.square() * typed_win_var.unsqueeze(1)).sum(dim=(2, 3))
        if self.num_static_features > 0 and typed_static_var is not None:
            assert g_stat is not None
            out_var = out_var + (g_stat.square() * typed_static_var.unsqueeze(1)).sum(dim=2)
        if skip_var_out is not None:
            out_var = out_var + skip_var_out
        if vov_var_out is not None:
            return out_var[:, 0], out_var[:, 1] + vov_var_out
        return out_var[:, 0], out_var[:, 1]

    def _validate_inputs(
        self,
        window_inputs: torch.Tensor,
        static_inputs: torch.Tensor | None,
        input_variance: torch.Tensor | None = None,
        static_variance: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if window_inputs.ndim != 3 or tuple(window_inputs.shape[1:]) != (
            self.window_size,
            self.num_features,
        ):
            raise ValueError(
                f"expected window_inputs [batch, {self.window_size}, {self.num_features}], "
                f"got {tuple(window_inputs.shape)}"
            )
        batch = window_inputs.shape[0]
        if self.num_static_features == 0:
            if static_inputs is not None and (
                static_inputs.ndim != 2 or static_inputs.shape != (batch, 0)
            ):
                raise ValueError(
                    f"expected empty static_inputs ({batch}, 0) when num_static_features=0, "
                    f"got {tuple(static_inputs.shape)}"
                )
            if static_variance is not None and (
                static_variance.ndim != 2 or static_variance.shape != (batch, 0)
            ):
                raise ValueError(
                    f"expected empty static_variance ({batch}, 0) when num_static_features=0, "
                    f"got {tuple(static_variance.shape)}"
                )
            resolved_static = None
        else:
            if static_inputs is None:
                raise ValueError(
                    f"static_inputs with shape [batch, {self.num_static_features}] is required"
                )
            if static_inputs.ndim != 2 or tuple(static_inputs.shape) != (
                batch,
                self.num_static_features,
            ):
                raise ValueError(
                    f"expected static_inputs [{batch}, {self.num_static_features}], "
                    f"got {tuple(static_inputs.shape)}"
                )
            if static_variance is not None and tuple(static_variance.shape) != (
                batch,
                self.num_static_features,
            ):
                raise ValueError(
                    f"static_variance shape {tuple(static_variance.shape)} must match "
                    f"static_inputs {tuple(static_inputs.shape)}"
                )
            resolved_static = static_inputs

        if input_variance is not None and input_variance.shape != window_inputs.shape:
            raise ValueError(
                f"input_variance shape {tuple(input_variance.shape)} must match "
                f"window_inputs {tuple(window_inputs.shape)}"
            )
        return window_inputs, resolved_static

    @torch.no_grad()
    def fit_summary_whitening(
        self,
        train_window_inputs: torch.Tensor,
        train_static_inputs: torch.Tensor | None = None,
        reg: float = 1e-3,
    ) -> None:
        """Fit centered ZCA whitening on training summary features.

        Note that the resulting summary_skip variance
        ``(s - s_bar)^T W diag(s_w^2) W^T (s - s_bar)`` is a posterior-precision-weighted
        generalized Mahalanobis quadratic form; it reduces to isotropic Euclidean
        Mahalanobis distance only when the summary_skip weight variances ``s_w^2`` are constant.
        """
        if self.summary_skip is None or len(train_window_inputs) < 2:
            return
        win_in, static_in = self._validate_inputs(train_window_inputs, train_static_inputs)
        first_layer = cast(BayesianLinear, self.bnn_layers[0])
        chunk_size = 16384
        n = len(win_in)
        sum_dim = int(self.summary_mean.shape[0])
        sum_s = torch.zeros(sum_dim, dtype=torch.float64)
        sum_ss = torch.zeros((sum_dim, sum_dim), dtype=torch.float64)
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            cpu_win = win_in[start:end].detach().to(device="cpu", dtype=torch.float32)
            cpu_static = (
                None
                if static_in is None
                else static_in[start:end].detach().to(device="cpu", dtype=torch.float32)
            )
            summary_chunk = self._summary_features(
                self._skip_source(cpu_win),
                None if cpu_static is None else self._skip_source(cpu_static),
            ).to(dtype=torch.float64)
            sum_s.add_(summary_chunk.sum(dim=0))
            sum_ss.add_(summary_chunk.T @ summary_chunk)
        mean = sum_s / float(n)
        cov = (
            sum_ss / float(n)
            - torch.outer(mean, mean)
            + reg * torch.eye(sum_dim, dtype=torch.float64)
        )
        sym = 0.5 * (cov + cov.T)
        eigvals, eigvecs = torch.linalg.eigh(sym)
        whiten = (eigvecs @ torch.diag(eigvals.clamp_min(reg).rsqrt()) @ eigvecs.T).to(
            device=first_layer.weight_mu.device,
            dtype=first_layer.weight_mu.dtype,
        )
        self.summary_mean.copy_(
            mean.to(
                device=first_layer.weight_mu.device,
                dtype=first_layer.weight_mu.dtype,
            )
        )
        self.summary_whiten.copy_(whiten)

    def _transform_precompute_chunk(
        self,
        win_chunk: torch.Tensor,
        static_chunk: torch.Tensor | None,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        typed_win = win_chunk.to(device=device, dtype=dtype)
        bounded_win = self._bound_inputs(typed_win)
        if static_chunk is not None:
            typed_static: torch.Tensor | None = static_chunk.to(device=device, dtype=dtype)
            bounded_static: torch.Tensor | None = self._bound_inputs(typed_static)
            assert bounded_static is not None
            flat_bounded = torch.cat((bounded_win.flatten(1), bounded_static), dim=-1).contiguous()
        else:
            typed_static = None
            bounded_static = None
            flat_bounded = bounded_win.flatten(1).contiguous()

        if self.summary_skip is not None:
            summary_raw = (
                self._summary_features(
                    self._skip_source(typed_win),
                    None if typed_static is None else self._skip_source(typed_static),
                )
                - self.summary_mean
            )
            summary_x: torch.Tensor | None = (summary_raw @ self.summary_whiten).contiguous()
        else:
            summary_x = None

        if self.vov_head is not None:
            vov_x: torch.Tensor | None = self._vov_features(
                bounded_win, bounded_static
            ).contiguous()
        else:
            vov_x = None
        return flat_bounded, summary_x, vov_x

    @torch.no_grad()
    def precompute_inputs(
        self,
        window_inputs: torch.Tensor,
        static_inputs: torch.Tensor | None = None,
        include_squares: bool = False,
    ) -> PrecomputedInputs:
        """Transform static dataset inputs once outside multi-epoch training loops."""
        win_in, static_in = self._validate_inputs(window_inputs, static_inputs)
        first_layer = cast(BayesianLinear, self.bnn_layers[0])
        device = first_layer.weight_mu.device
        dtype = first_layer.weight_mu.dtype
        chunk_size = 32768
        n = len(win_in)

        if n <= chunk_size:
            flat_bounded, summary_x, vov_x = self._transform_precompute_chunk(
                win_in, static_in, device, dtype
            )
            flat_bounded_sq = flat_bounded.square() if include_squares else None
            summary_x_sq = summary_x.square() if include_squares and summary_x is not None else None
            vov_x_sq = vov_x.square() if include_squares and vov_x is not None else None
            return PrecomputedInputs(
                flat_bounded=flat_bounded,
                flat_bounded_sq=flat_bounded_sq,
                summary_x=summary_x,
                summary_x_sq=summary_x_sq,
                vov_x=vov_x,
                vov_x_sq=vov_x_sq,
            )

        layer0_w = first_layer.in_features
        flat_bounded = torch.empty((n, layer0_w), device=device, dtype=dtype)
        flat_bounded_sq = (
            torch.empty((n, layer0_w), device=device, dtype=dtype) if include_squares else None
        )
        if self.summary_skip is not None:
            sum_dim = int(self.summary_mean.shape[0])
            summary_x = torch.empty((n, sum_dim), device=device, dtype=dtype)
            summary_x_sq = (
                torch.empty((n, sum_dim), device=device, dtype=dtype) if include_squares else None
            )
        else:
            summary_x = None
            summary_x_sq = None
        if self.vov_head is not None:
            vov_dim = self.vov_head.in_features
            vov_x = torch.empty((n, vov_dim), device=device, dtype=dtype)
            vov_x_sq = (
                torch.empty((n, vov_dim), device=device, dtype=dtype) if include_squares else None
            )
        else:
            vov_x = None
            vov_x_sq = None

        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            fb_c, sx_c, vx_c = self._transform_precompute_chunk(
                win_in[start:end],
                None if static_in is None else static_in[start:end],
                device,
                dtype,
            )
            flat_bounded[start:end].copy_(fb_c)
            if flat_bounded_sq is not None:
                torch.square(fb_c, out=flat_bounded_sq[start:end])
            if summary_x is not None and sx_c is not None:
                summary_x[start:end].copy_(sx_c)
                if summary_x_sq is not None:
                    torch.square(sx_c, out=summary_x_sq[start:end])
            if vov_x is not None and vx_c is not None:
                vov_x[start:end].copy_(vx_c)
                if vov_x_sq is not None:
                    torch.square(vx_c, out=vov_x_sq[start:end])

        return PrecomputedInputs(
            flat_bounded=flat_bounded,
            flat_bounded_sq=flat_bounded_sq,
            summary_x=summary_x,
            summary_x_sq=summary_x_sq,
            vov_x=vov_x,
            vov_x_sq=vov_x_sq,
        )

    def _moments_from_parts(
        self,
        flat_bounded: torch.Tensor,
        summary_x: torch.Tensor | None,
        vov_x: torch.Tensor | None,
        *,
        flat_bounded_sq: torch.Tensor | None = None,
        summary_x_sq: torch.Tensor | None = None,
        vov_x_sq: torch.Tensor | None = None,
        flat_input_variance: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        value = flat_bounded
        variance: torch.Tensor | None = flat_input_variance
        last_idx = len(self.bnn_layers) - 1
        penultimate_idx = last_idx - 1
        offdiag_cov_utri: torch.Tensor | None = None

        for index, module in enumerate(self.bnn_layers):
            layer = cast(BayesianLinear, module)
            prev_var = variance
            value, variance = layer.forward_moments(
                value,
                variance,
                input_sq=flat_bounded_sq if index == 0 else None,
            )
            if index < last_idx:
                if (
                    index == penultimate_idx
                    and prev_var is not None
                    and self._utri_idx_i is not None
                    and self._utri_idx_j is not None
                ):
                    p_utri = layer._eval_p_utri(self._utri_idx_i, self._utri_idx_j)
                    cov_z_utri = F.linear(prev_var.clamp_min(0.0), p_utri)
                    value, variance, offdiag_cov_utri = npn_moments_and_offdiag_utri(
                        value,
                        variance,
                        cov_z_utri,
                        self._utri_idx_i,
                        self._utri_idx_j,
                        r=self.activation.r,
                        q=self.activation.q,
                        tau=self.activation.tau,
                        alpha=self.activation.alpha,
                    )
                else:
                    value, variance = self.activation.forward_moments(value, variance)
            elif (
                offdiag_cov_utri is not None
                and self._utri_idx_i is not None
                and self._utri_idx_j is not None
            ):
                w_out_utri = layer._eval_w_out_utri(self._utri_idx_i, self._utri_idx_j)
                offdiag_out_var = 2.0 * F.linear(offdiag_cov_utri, w_out_utri)
                variance = (variance + offdiag_out_var).clamp_min(0.0)
        assert variance is not None

        if self.summary_skip is not None and summary_x is not None:
            skip_mean, skip_var = self.summary_skip.forward_moments(
                summary_x,
                None,
                input_sq=summary_x_sq,
            )
            value = value + skip_mean
            variance = variance + skip_var

        mean_col, var_col = value[:, 0], value[:, 1]
        epi_col, vvar_col = variance[:, 0], variance[:, 1]

        if self.vov_head is not None and vov_x is not None:
            vov_mean, vov_var = self.vov_head.forward_moments(vov_x, None, input_sq=vov_x_sq)
            var_col = var_col + vov_mean.squeeze(-1)
            vvar_col = vvar_col + vov_var.squeeze(-1)

        return mean_col, var_col, epi_col, vvar_col

    def _moments(
        self,
        window_inputs: torch.Tensor,
        static_inputs: torch.Tensor | None = None,
        input_variance: torch.Tensor | None = None,
        static_variance: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        win_in, static_in = self._validate_inputs(
            window_inputs, static_inputs, input_variance, static_variance
        )
        first_layer = cast(BayesianLinear, self.bnn_layers[0])
        device = first_layer.weight_mu.device
        dtype = first_layer.weight_mu.dtype
        typed_win = win_in.to(device=device, dtype=dtype)
        typed_static = None if static_in is None else static_in.to(device=device, dtype=dtype)
        has_uncertainty = input_variance is not None or static_variance is not None
        if not has_uncertainty:
            bounded_win = self._bound_inputs(typed_win)
            if typed_static is not None:
                bounded_static: torch.Tensor | None = self._bound_inputs(typed_static)
                assert bounded_static is not None
                flat_bounded = torch.cat((bounded_win.flatten(1), bounded_static), dim=-1)
            else:
                bounded_static = None
                flat_bounded = bounded_win.flatten(1)

            if self.summary_skip is not None:
                win_skip = self._skip_source(typed_win)
                static_skip = None if typed_static is None else self._skip_source(typed_static)
                summary_x = (
                    self._summary_features(win_skip, static_skip) - self.summary_mean
                ) @ self.summary_whiten
            else:
                summary_x = None

            vov_x = (
                self._vov_features(bounded_win, bounded_static)
                if self.vov_head is not None
                else None
            )
            return self._moments_from_parts(flat_bounded, summary_x, vov_x)

        typed_win_var: torch.Tensor | None = None
        if input_variance is not None:
            typed_win_var = input_variance.to(device=device, dtype=dtype)
            if not torch.isfinite(typed_win_var).all() or bool(torch.any(typed_win_var < 0.0)):
                raise ValueError("input_variance must be finite and non-negative")

        typed_static_var: torch.Tensor | None = None
        if self.num_static_features > 0 and static_variance is not None:
            typed_static_var = static_variance.to(device=device, dtype=dtype)
            if not torch.isfinite(typed_static_var).all() or bool(
                torch.any(typed_static_var < 0.0)
            ):
                raise ValueError("static_variance must be finite and non-negative")

        bounded_win, win_deriv = self._bound_inputs_with_deriv(typed_win)
        if typed_static is not None:
            bounded_static, static_deriv = self._bound_inputs_with_deriv(typed_static)
            flat_bounded = torch.cat((bounded_win.flatten(1), bounded_static), dim=-1)
        else:
            bounded_static = None
            static_deriv = None
            flat_bounded = bounded_win.flatten(1)

        if self.summary_skip is None:
            win_var_flat = (
                torch.zeros(
                    (typed_win.shape[0], self.window_size * self.num_features),
                    device=device,
                    dtype=dtype,
                )
                if typed_win_var is None
                else (win_deriv.square() * typed_win_var).flatten(1)
            )
            if self.num_static_features > 0:
                assert typed_static is not None and static_deriv is not None
                static_var_flat = (
                    torch.zeros_like(typed_static)
                    if typed_static_var is None
                    else static_deriv.square() * typed_static_var
                )
                flat_var = torch.cat((win_var_flat, static_var_flat), dim=-1)
            else:
                flat_var = win_var_flat
            return self._moments_from_parts(
                flat_bounded,
                None,
                None,
                flat_input_variance=flat_var,
            )

        win_skip = self._skip_source(typed_win)
        static_skip = None if typed_static is None else self._skip_source(typed_static)
        summary_x = (
            self._summary_features(win_skip, static_skip) - self.summary_mean
        ) @ self.summary_whiten
        vov_x = (
            self._vov_features(bounded_win, bounded_static) if self.vov_head is not None else None
        )
        mean_col, var_col, epi_col, vvar_col = self._moments_from_parts(
            flat_bounded,
            summary_x,
            vov_x,
        )
        in_epi_var, in_vvar = self._composite_input_variance(
            typed_win,
            win_deriv,
            flat_bounded,
            win_skip,
            bounded_win,
            typed_win_var,
            typed_static=typed_static,
            static_deriv=static_deriv,
            static_skip=static_skip,
            bounded_static=bounded_static,
            typed_static_var=typed_static_var,
        )
        return mean_col, var_col, epi_col + in_epi_var, vvar_col + in_vvar

    def _head_from_moments(
        self,
        mean: torch.Tensor,
        raw_var_mean: torch.Tensor,
        raw_epistemic: torch.Tensor,
        raw_var_variance: torch.Tensor,
    ) -> ModelOutput:
        clamped_var_variance = raw_var_variance.clamp_min(0.0)
        aleatoric, _ = lognormal_aleatoric_moments(
            raw_var_mean,
            clamped_var_variance,
            log_min=LOG_VARIANCE_MIN,
            log_range=LOG_VARIANCE_RANGE,
            variance_floor=self.variance_floor,
            return_var_log_var=False,
        )
        epistemic = raw_epistemic.clamp_min(0.0)
        total = aleatoric + epistemic
        if self.track_clamp_stats and not torch.is_grad_enabled():
            probit_arg = raw_var_mean * torch.rsqrt(1.0 + (math.pi / 8.0) * clamped_var_variance)
            self._record_clamp_stats(probit_arg, raw_var_variance, raw_epistemic)
        return ModelOutput(mean, aleatoric, epistemic, total)

    def forward_precomputed(self, precomputed: PrecomputedInputs) -> ModelOutput:
        mean_col, var_col, epi_col, vvar_col = self._moments_from_parts(
            precomputed.flat_bounded,
            precomputed.summary_x,
            precomputed.vov_x,
            flat_bounded_sq=precomputed.flat_bounded_sq,
            summary_x_sq=precomputed.summary_x_sq,
            vov_x_sq=precomputed.vov_x_sq,
        )
        return self._head_from_moments(mean_col, var_col, epi_col, vvar_col)

    def forward(
        self,
        window_inputs: torch.Tensor,
        static_inputs: torch.Tensor | None = None,
        input_variance: torch.Tensor | None = None,
        static_variance: torch.Tensor | None = None,
    ) -> ModelOutput:
        mean_col, var_col, epi_col, vvar_col = self._moments(
            window_inputs,
            static_inputs=static_inputs,
            input_variance=input_variance,
            static_variance=static_variance,
        )
        return self._head_from_moments(mean_col, var_col, epi_col, vvar_col)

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
        floor_hits = (raw_var_variance < 0.0).sum(dtype=torch.int64) + (raw_epistemic < 0.0).sum(
            dtype=torch.int64
        )
        pair = torch.stack((sat_hits, floor_hits))
        if self._clamp_device_counts is None or self._clamp_device_counts.device != pair.device:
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

    @torch.inference_mode()
    def predict(
        self,
        window_inputs: torch.Tensor,
        static_inputs: torch.Tensor | None = None,
        input_variance: torch.Tensor | None = None,
        static_variance: torch.Tensor | None = None,
    ) -> ModelOutput:
        was_training = self.training
        self.eval()
        try:
            return self(
                window_inputs,
                static_inputs=static_inputs,
                input_variance=input_variance,
                static_variance=static_variance,
            )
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
        total = self.bnn_layers[0].kl_divergence()
        for layer in self._all_bayesian_layers()[1:]:
            total = total + layer.kl_divergence()
        return total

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
                "input_width": (self.window_size * self.num_features + self.num_static_features),
                "dynamic_features": self.num_features,
                "static_features": self.num_static_features,
                "hidden_sizes": ",".join(str(w) for w in self.hidden_sizes),
                "output_width": 2,
                "summary_skip": "on" if self.summary_skip is not None else "off",
                "parameter_count": self.count_parameters(),
                "kl_divergence": float(self.kl_divergence().item()),
                "mean_posterior_std": float(posterior_scales.mean().item()),
                "clamp_forward_calls": clamp.forward_calls,
                "clamp_log_variance_max_count": clamp.log_variance_max_clamp_count,
                "clamp_log_variance_max_fraction": (clamp.log_variance_max_clamp_fraction),
                "clamp_variance_floor_count": clamp.variance_floor_count,
                "clamp_variance_floor_fraction": clamp.variance_floor_fraction,
            }
            for idx, width in enumerate(self.hidden_sizes, start=1):
                result[f"hidden_width_{idx}"] = width
            return result

    def validate(self) -> None:
        if int(self.architecture_version.item()) != 3:
            raise ValueError("unsupported model architecture version")
        expected = (
            self.window_size * self.num_features + self.num_static_features,
            *self.hidden_sizes,
            2,
        )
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


__all__ = [
    "BayesianLinear",
    "BayesianReturnModel",
    "ClampStats",
    "LOG_VARIANCE_MAX",
    "LOG_VARIANCE_MIN",
    "LOG_VARIANCE_RANGE",
    "ModelOutput",
    "NPNActivation",
    "PrecomputedInputs",
]
