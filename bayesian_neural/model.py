"""Fully connected diagonal-PFP Bayesian neural return model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from .probability import npn_moments

_LOG_VARIANCE_CLAMP_MAX = 30.0


@dataclass(frozen=True, slots=True)
class ClampStats:
    """Counts of numerical clamps that bound during no-grad forward passes.

    ``variance_floor_count`` covers variance outputs driven below their zero
    floor by moment propagation; the total-variance floor cannot bind because
    the aleatoric term is strictly positive.
    """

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
    """Factorized Gaussian linear layer with analytical output moments.

    The weight prior is ``N(prior_mean, prior_std^2)`` elementwise: a scalar
    ``prior_std`` and a zero mean unless ``prior_mean`` / ``prior_std_map``
    are supplied.  ``prior_mean`` (same shape as the weight matrix) gives
    selected weights an informative prior mean so the KL term holds them near
    a chosen direction ("concept prior") while the likelihood refines it.
    ``prior_std_map`` (same shape) is an elementwise prior scale, used to
    tighten the prior on exactly the concept weights.  The bias prior always
    stays zero-mean with the scalar ``prior_std``.  When both optional maps
    are ``None`` the layer is bit-identical to the historical zero-mean path,
    including its ``state_dict`` schema.
    """

    prior_std: torch.Tensor

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        prior_std: float,
        rho_init: float,
        std_floor: float,
        prior_mean: torch.Tensor | None = None,
        prior_std_map: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("linear dimensions must be positive")
        if prior_std <= 0.0 or std_floor <= 0.0:
            raise ValueError("prior_std and std_floor must be positive")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.std_floor = float(std_floor)
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_rho = nn.Parameter(torch.empty(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_rho = nn.Parameter(torch.empty(out_features))
        self.register_buffer("prior_std", torch.tensor(float(prior_std)))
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

    def reset_parameters(self, rho_init: float = -3.0) -> None:
        nn.init.xavier_uniform_(self.weight_mu)
        nn.init.zeros_(self.bias_mu)
        nn.init.constant_(self.weight_rho, rho_init)
        nn.init.constant_(self.bias_rho, rho_init)

    def posterior_std(self) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self.std_floor + F.softplus(self.weight_rho),
            self.std_floor + F.softplus(self.bias_rho),
        )

    def forward_moments(
        self,
        input_mean: torch.Tensor,
        input_variance: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Propagate independent Gaussian input coordinates analytically."""
        if input_mean.ndim != 2 or input_variance.shape != input_mean.shape:
            raise ValueError("linear moments require [batch, features] arrays")
        if input_mean.shape[-1] != self.in_features:
            raise ValueError("linear input width is incorrect")
        input_variance = input_variance.clamp_min(0.0)
        weight_std, bias_std = self.posterior_std()
        weight_variance = weight_std.square()
        bias_variance = bias_std.square()
        output_mean = F.linear(input_mean, self.weight_mu, self.bias_mu)
        output_variance = F.linear(
            input_variance,
            self.weight_mu.square() + weight_variance,
            bias_variance,
        ) + F.linear(input_mean.square(), weight_variance)
        return output_mean, output_variance.clamp_min(0.0)

    def kl_divergence(self) -> torch.Tensor:
        """Analytical KL from the factorized posterior to the weight prior.

        Weights: ``KL(N(mu, sigma^2) || N(prior_mean, prior_std^2))``
        elementwise, where ``prior_mean``/``prior_std`` fall back to zero and
        the scalar ``prior_std`` buffer when the optional maps are absent.
        The bias prior is always zero-mean with the scalar ``prior_std``.
        Without the optional maps the expression is the historical formula,
        term for term.
        """
        weight_std, bias_std = self.posterior_std()
        prior_variance = self.prior_std.square()
        weight_prior_variance = (
            self.weight_prior_std_map.square()
            if self.weight_prior_std_map is not None
            else prior_variance
        )
        weight_mean = (
            self.weight_mu - self.weight_prior_mean
            if self.weight_prior_mean is not None
            else self.weight_mu
        )
        terms = []
        for mean, std, mean_prior_variance in (
            (weight_mean, weight_std, weight_prior_variance),
            (self.bias_mu, bias_std, prior_variance),
        ):
            variance = std.square()
            terms.append(
                0.5
                * (
                    torch.log(mean_prior_variance / variance)
                    + (variance + mean.square()) / mean_prior_variance
                    - 1.0
                ).sum()
            )
        return torch.stack(terms).sum()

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
    """The scalar NPN activation used between Bayesian linear layers."""

    def __init__(self, r: float = 1.0, q: float = 2.0, tau: float = 1.0) -> None:
        super().__init__()
        if q <= 0.0 or tau <= 0.0:
            raise ValueError("q and tau must be positive")
        self.r = float(r)
        self.q = float(q)
        self.tau = float(tau)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.r - self.q * torch.exp(-self.tau * value.square() / 2.0)

    def forward_moments(
        self,
        mean: torch.Tensor,
        variance: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return npn_moments(
            mean,
            variance,
            r=self.r,
            q=self.q,
            tau=self.tau,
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
    """One analytical diagonal-PFP BNN for the delayed-return target.

    The fixed network is ``window * features -> 128 -> 64 -> 2``.  Hidden
    diagonal Gaussian moments are propagated through NPN activations; no
    stochastic forward operation is needed for prediction.

    Variance skip (phase 10, off by default)
    ---------------------------------------
    ``variance_skip`` lists input-channel indices whose bar-0 values ``s``
    feed a *deterministic*, zero-initialized linear term ``w @ s`` added to
    the network's log-variance output coordinate only (the mean path, the
    epistemic propagation, and the ``state_dict`` schema are untouched when
    the skip is empty).  Moment math under the exact ADF propagation, with
    ``A`` the log-variance latent (a random variable through the weight
    posterior) and ``s`` a fixed function of the conditioned-on inputs:

      * deterministic skip (implemented): ``A' = A + w @ s`` with ``w`` a
        plain parameter, so ``w @ s`` is deterministic;
        ``E[A'] = E[A] + w @ s`` and ``Var[A'] = Var[A]`` -- exact, no new
        variance and no covariance term.  The aleatoric moment keeps the
        model's existing formula ``E[exp(A')] = exp(E[A'] + Var[A']/2)`` with
        the shifted mean, so a zero-initialized ``w`` reproduces the
        no-skip model bitwise and the NLL gradient alone opens the skip.
      * a Bayesian skip (``w`` itself Gaussian, independent of the network
        weights under the factorized posterior, ``s`` fixed) would instead
        add ``E[w] @ s`` to the mean and ``s @ diag(Var[w]) @ s`` to the
        variance -- a linear term ``a @ x`` contributes ``x @ S @ x`` when
        ``a`` is Bayesian.  That is also exact under the factorization, but
        at the near-init posterior selected by the residual recipes
        (phase 9: posterior std ~0.99x prior) the ``s @ S @ s`` term is
        prior-driven (~|s|^2 * prior_std^2 ~ 0.1-0.4 in log-space for
        z-scored RV columns), inflating the aleatoric floor e^0.1..e^0.4
        before any training; it is therefore deliberately not enabled.
    """

    hidden_sizes = (128, 64)
    bnn_layers: nn.ModuleList
    architecture_version: torch.Tensor
    variance_skip_weight: nn.Parameter

    def __init__(
        self,
        window_size: int = 61,
        num_features: int = 6,
        *,
        prior_std: float = 0.05,
        rho_init: float = -3.0,
        variance_floor: float = 1e-6,
        hidden_sizes: tuple[int, int] = (128, 64),
        variance_skip: tuple[int, ...] = (),
        concept_priors: dict[int, torch.Tensor] | None = None,
        concept_prior_stds: dict[int, torch.Tensor] | None = None,
    ) -> None:
        super().__init__()
        if window_size <= 0 or num_features <= 0:
            raise ValueError("window_size and num_features must be positive")
        if variance_floor <= 0.0:
            raise ValueError("variance_floor must be positive")
        if len(hidden_sizes) != 2 or any(int(value) <= 0 for value in hidden_sizes):
            raise ValueError("hidden_sizes must contain two positive widths")
        self.window_size = int(window_size)
        self.num_features = int(num_features)
        # Instance attribute shadowing the class-level default; the default
        # value keeps the historical (128, 64) architecture bit-identical.
        self.hidden_sizes = (int(hidden_sizes[0]), int(hidden_sizes[1]))
        self.variance_floor = float(variance_floor)
        skip_channels = tuple(int(channel) for channel in variance_skip)
        if len(set(skip_channels)) != len(skip_channels):
            raise ValueError("variance_skip channels must be unique")
        if any(channel < 0 or channel >= self.num_features for channel in skip_channels):
            raise ValueError(
                f"variance_skip channels must be in [0, {self.num_features})"
            )
        self.variance_skip_channels = skip_channels
        if skip_channels:
            # Deterministic (no posterior uncertainty): zero-initialized so
            # the skip-enabled model starts bitwise at the no-skip behavior.
            self.variance_skip_weight = nn.Parameter(torch.zeros(len(skip_channels)))
        widths = (self.window_size * self.num_features, *self.hidden_sizes, 2)
        # Concept priors attach informative weight-prior means (and optional
        # elementwise prior scales) to hidden layers by index: 0 is the input
        # layer, 1 the single hidden layer. The output head (index 2) is
        # excluded: concepts shape representations, not prediction heads.
        for name, spec in (
            ("concept_priors", concept_priors),
            ("concept_prior_stds", concept_prior_stds),
        ):
            if spec is None:
                continue
            for index, value in spec.items():
                layer_index = int(index)
                if layer_index not in (0, 1) or layer_index != index:
                    raise ValueError(
                        f"{name} layer index must be 0 (input) or 1 (hidden); "
                        f"got {index!r} (the output head never carries concepts)"
                    )
                expected = (widths[layer_index + 1], widths[layer_index])
                tensor = torch.as_tensor(value)
                if tuple(tensor.shape) != expected:
                    raise ValueError(
                        f"{name}[{layer_index}] must have shape {expected}, "
                        f"got {tuple(tensor.shape)}"
                    )
        layers = []
        for index in range(len(widths) - 1):
            layers.append(
                BayesianLinear(
                    widths[index],
                    widths[index + 1],
                    prior_std=prior_std,
                    rho_init=rho_init,
                    std_floor=variance_floor,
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
        self.activation = NPNActivation()
        self.register_buffer("architecture_version", torch.tensor(1, dtype=torch.int64))
        # Plain ints, deliberately not buffers: clamp telemetry must not enter
        # state_dict or checkpoint schemas.
        self._clamp_forward_calls = 0
        self._clamp_elements_observed = 0
        self._clamp_log_variance_max_hits = 0
        self._clamp_variance_floor_hits = 0

    def _moments(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if inputs.ndim != 3 or tuple(inputs.shape[1:]) != (
            self.window_size,
            self.num_features,
        ):
            raise ValueError(
                f"expected [batch, {self.window_size}, {self.num_features}], "
                f"got {tuple(inputs.shape)}"
            )
        first_layer = cast(BayesianLinear, self.bnn_layers[0])
        flat_inputs = inputs.to(
            device=first_layer.weight_mu.device,
            dtype=first_layer.weight_mu.dtype,
        ).flatten(1)
        value = flat_inputs
        variance = torch.zeros_like(value)
        for index, module in enumerate(self.bnn_layers):
            layer = cast(BayesianLinear, module)
            value, variance = layer.forward_moments(value, variance)
            if index < len(self.bnn_layers) - 1:
                value, variance = self.activation.forward_moments(value, variance)
        if self.variance_skip_channels:
            # Bar-0 values of the configured channels: the per-anchor RV
            # columns are constant across the window's bars, and bar 0 is the
            # representative per-example slice (phase-8 drift-table
            # convention).  Deterministic skip: shifts E[log var] by
            # ``w @ s`` and leaves Var[log var] untouched (exact -- see the
            # class docstring); the mean coordinate is not modified, so the
            # epistemic moments are unchanged element-for-element.
            skip_values = flat_inputs[:, list(self.variance_skip_channels)]
            value = torch.stack(
                (
                    value[..., 0],
                    value[..., 1] + skip_values @ self.variance_skip_weight,
                ),
                dim=-1,
            )
        return value, variance

    def forward(self, inputs: torch.Tensor) -> ModelOutput:
        output_mean, output_variance = self._moments(inputs)
        mean, log_variance_mean = output_mean.unbind(dim=-1)
        raw_epistemic = output_variance[:, 0]
        raw_log_variance_variance = output_variance[:, 1]
        log_variance_variance = raw_log_variance_variance.clamp_min(0.0)
        # E[exp(A)] for the Gaussian log-variance latent A.
        expected_log_variance = log_variance_mean + 0.5 * log_variance_variance
        aleatoric = self.variance_floor + torch.exp(
            expected_log_variance.clamp(max=_LOG_VARIANCE_CLAMP_MAX)
        )
        epistemic = raw_epistemic.clamp_min(0.0)
        total = (aleatoric + epistemic).clamp_min(self.variance_floor)
        if not torch.is_grad_enabled():
            self._record_clamp_stats(
                expected_log_variance,
                raw_log_variance_variance,
                raw_epistemic,
            )
        return ModelOutput(mean, aleatoric, epistemic, total)

    @torch.no_grad()
    def _record_clamp_stats(
        self,
        expected_log_variance: torch.Tensor,
        raw_log_variance_variance: torch.Tensor,
        raw_epistemic: torch.Tensor,
    ) -> None:
        """Accumulate clamp-binding counts without holding autograd graph."""
        self._clamp_forward_calls += 1
        self._clamp_elements_observed += int(expected_log_variance.numel())
        self._clamp_log_variance_max_hits += int(
            (expected_log_variance > _LOG_VARIANCE_CLAMP_MAX).sum()
        )
        self._clamp_variance_floor_hits += int(
            (raw_log_variance_variance < 0.0).sum() + (raw_epistemic < 0.0).sum()
        )

    @property
    def clamp_stats(self) -> ClampStats:
        """Clamp-binding counts and fractions since the last reset."""
        return ClampStats(
            forward_calls=self._clamp_forward_calls,
            elements_observed=self._clamp_elements_observed,
            log_variance_max_clamp_count=self._clamp_log_variance_max_hits,
            variance_floor_count=self._clamp_variance_floor_hits,
        )

    def reset_clamp_stats(self) -> None:
        """Zero the accumulated clamp counters."""
        self._clamp_forward_calls = 0
        self._clamp_elements_observed = 0
        self._clamp_log_variance_max_hits = 0
        self._clamp_variance_floor_hits = 0

    @torch.no_grad()
    def predict(self, inputs: torch.Tensor) -> ModelOutput:
        was_training = self.training
        self.eval()
        try:
            return self(inputs)
        finally:
            self.train(was_training)

    def kl_divergence(self) -> torch.Tensor:
        return torch.stack(
            [cast(BayesianLinear, layer).kl_divergence() for layer in self.bnn_layers]
        ).sum()

    def count_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def diagnostics(self) -> dict[str, float | int | str]:
        with torch.no_grad():
            posterior_scales = torch.cat(
                [
                    cast(BayesianLinear, layer).posterior_std()[0].reshape(-1)
                    for layer in self.bnn_layers
                ]
                + [
                    cast(BayesianLinear, layer).posterior_std()[1].reshape(-1)
                    for layer in self.bnn_layers
                ]
            )
            clamp = self.clamp_stats
            return {
                "architecture": "diagonal_pfp_gaussian",
                "input_width": self.window_size * self.num_features,
                "hidden_width_1": self.hidden_sizes[0],
                "hidden_width_2": self.hidden_sizes[1],
                "output_width": 2,
                "variance_skip": (
                    ",".join(str(channel) for channel in self.variance_skip_channels)
                    or "off"
                ),
                "parameter_count": self.count_parameters(),
                "kl_divergence": float(self.kl_divergence()),
                "mean_posterior_std": float(posterior_scales.mean()),
                "clamp_forward_calls": clamp.forward_calls,
                "clamp_log_variance_max_count": clamp.log_variance_max_clamp_count,
                "clamp_log_variance_max_fraction": (
                    clamp.log_variance_max_clamp_fraction
                ),
                "clamp_variance_floor_count": clamp.variance_floor_count,
                "clamp_variance_floor_fraction": clamp.variance_floor_fraction,
            }

    def validate(self) -> None:
        if self.architecture_version.item() != 1:
            raise ValueError("unsupported model architecture version")
        if len(self.bnn_layers) != 3:
            raise ValueError("model must contain exactly three Bayesian linear layers")
        expected = (self.window_size * self.num_features, *self.hidden_sizes, 2)
        actual = tuple(
            [cast(BayesianLinear, self.bnn_layers[0]).in_features]
            + [cast(BayesianLinear, layer).out_features for layer in self.bnn_layers]
        )
        if actual != expected:
            raise ValueError(f"model architecture is {actual}, expected {expected}")
        for module in self.bnn_layers:
            cast(BayesianLinear, module).validate()


__all__ = [
    "BayesianLinear",
    "BayesianReturnModel",
    "ClampStats",
    "ModelOutput",
    "NPNActivation",
]
