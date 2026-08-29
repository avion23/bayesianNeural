"""Closed-form static and dynamic Normal-Inverse-Gamma primitives."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

_EPS_PROBABILITY = 1e-7


def inverse_softplus(value: float) -> float:
    if value <= 0.0:
        raise ValueError("inverse_softplus requires a positive value")
    return value if value > 20.0 else math.log(math.expm1(value))


def positive_std(raw: torch.Tensor, minimum: float) -> torch.Tensor:
    if minimum <= 0.0:
        raise ValueError("minimum must be positive")
    return raw.new_tensor(float(minimum)) + F.softplus(raw)


def positive_scalar(raw: torch.Tensor, minimum: float = 1e-8) -> torch.Tensor:
    if minimum <= 0.0:
        raise ValueError("minimum must be positive")
    return raw.new_tensor(float(minimum)) + F.softplus(raw)


def bounded_value(
    raw: torch.Tensor,
    minimum: float,
    maximum: float,
) -> torch.Tensor:
    """Smoothly map one unconstrained scalar to an open bounded interval."""
    if not 0.0 < minimum < maximum:
        raise ValueError("0 < minimum < maximum required")
    return raw.new_tensor(minimum) + (maximum - minimum) * torch.sigmoid(raw)


def inverse_bounded_value(value: float, minimum: float, maximum: float) -> float:
    if not minimum < value < maximum:
        raise ValueError("minimum < value < maximum required")
    probability = (value - minimum) / (maximum - minimum)
    return math.log(probability / (1.0 - probability))


def _stable_nonnegative_quadratic(
    weighted_target_square: torch.Tensor,
    information: torch.Tensor,
    posterior_mean: torch.Tensor,
) -> torch.Tensor:
    """Return y'Wy-h'P^-1h, rejecting material negative roundoff.

    The Schur complement is non-negative in exact arithmetic. Silently clamping
    a materially negative value would manufacture evidence, so only errors at
    floating-point roundoff scale are projected back to zero.
    """
    fitted = torch.dot(information, posterior_mean)
    residual = weighted_target_square - fitted
    tolerance = (
        256.0
        * torch.finfo(residual.dtype).eps
        * (weighted_target_square.abs() + fitted.abs() + 1.0)
    )
    if float(residual.detach()) < -float(tolerance.detach()):
        raise FloatingPointError(
            "negative conjugate residual quadratic exceeds roundoff tolerance"
        )
    return residual.clamp_min(0.0)


@dataclass(frozen=True, slots=True)
class StaticPosterior:
    mean: torch.Tensor
    precision_cholesky: torch.Tensor
    variance_shape: torch.Tensor
    variance_scale: torch.Tensor
    negative_log_evidence: torch.Tensor

    def validate(self) -> None:
        dimension = self.mean.numel()
        if self.mean.shape != (dimension,):
            raise ValueError("static posterior mean must be one-dimensional")
        if self.precision_cholesky.shape != (dimension, dimension):
            raise ValueError("static posterior precision has the wrong shape")
        if self.variance_shape.numel() != 1 or self.variance_scale.numel() != 1:
            raise ValueError("static posterior variance parameters must be scalar")
        values = (
            self.mean,
            self.precision_cholesky,
            self.variance_shape,
            self.variance_scale,
        )
        if any(not torch.isfinite(value).all() for value in values):
            raise ValueError("static posterior contains non-finite values")
        tolerance = 64.0 * torch.finfo(self.precision_cholesky.dtype).eps
        if not torch.allclose(
            self.precision_cholesky,
            torch.tril(self.precision_cholesky),
            rtol=0.0,
            atol=tolerance,
        ):
            raise ValueError("static posterior precision must be lower triangular")
        if bool(torch.any(torch.diagonal(self.precision_cholesky) <= 0.0)):
            raise ValueError("static posterior precision diagonal must be positive")
        if bool(self.variance_shape <= 1.0) or bool(self.variance_scale <= 0.0):
            raise ValueError("static posterior variance parameters are invalid")


@dataclass(frozen=True, slots=True)
class DynamicState:
    mean: torch.Tensor
    covariance_scale: torch.Tensor
    variance_shape: torch.Tensor
    variance_scale: torch.Tensor

    def validate(self, *, check_psd: bool = False) -> None:
        dimension = self.mean.numel()
        if self.mean.shape != (dimension,):
            raise ValueError("dynamic mean must be one-dimensional")
        if self.covariance_scale.shape != (dimension, dimension):
            raise ValueError("dynamic covariance has the wrong shape")
        if self.variance_shape.numel() != 1 or self.variance_scale.numel() != 1:
            raise ValueError("dynamic variance parameters must be scalar")
        values = (
            self.mean,
            self.covariance_scale,
            self.variance_shape,
            self.variance_scale,
        )
        if any(not torch.isfinite(value).all() for value in values):
            raise ValueError("dynamic state contains non-finite values")
        tolerance = 64.0 * torch.finfo(self.covariance_scale.dtype).eps
        if not torch.allclose(
            self.covariance_scale,
            self.covariance_scale.T,
            rtol=0.0,
            atol=tolerance,
        ):
            raise ValueError("dynamic covariance must be symmetric")
        if bool(torch.any(torch.diagonal(self.covariance_scale) < -tolerance)):
            raise ValueError("dynamic covariance has a negative diagonal")
        if check_psd:
            symmetric = 0.5 * (self.covariance_scale + self.covariance_scale.T)
            scale = max(
                1.0,
                float(torch.diagonal(symmetric).abs().max()),
            )
            psd_tolerance = (
                256.0 * torch.finfo(symmetric.dtype).eps * max(1, dimension) * scale
            )
            if float(torch.linalg.eigvalsh(symmetric).min()) < -psd_tolerance:
                raise ValueError("dynamic covariance is not positive semidefinite")
        if bool(self.variance_shape <= 1.0) or bool(self.variance_scale <= 0.0):
            raise ValueError("dynamic variance parameters are invalid")


@dataclass(frozen=True, slots=True)
class DynamicPrior:
    covariance_scale: torch.Tensor
    variance_shape: torch.Tensor
    variance_scale: torch.Tensor


@dataclass(frozen=True, slots=True)
class PredictiveMoments:
    location: torch.Tensor
    scale: torch.Tensor
    degrees_of_freedom: torch.Tensor
    epistemic_variance: torch.Tensor
    aleatoric_variance: torch.Tensor
    total_variance: torch.Tensor
    leverage: torch.Tensor


def normal_inverse_gamma_negative_log_evidence(
    posterior_precision: torch.Tensor,
    information: torch.Tensor,
    weighted_target_square: torch.Tensor,
    log_relative_variance_determinant: torch.Tensor,
    prior_precision: torch.Tensor,
    variance_shape_prior: torch.Tensor | float,
    variance_scale_prior: torch.Tensor | float,
    sample_count: int,
) -> torch.Tensor:
    """Exact collapsed evidence for a heteroscedastic Bayesian linear model."""
    if sample_count <= 0:
        raise ValueError("sample_count must be positive")
    if posterior_precision.dim() != 2 or (
        posterior_precision.shape[0] != posterior_precision.shape[1]
    ):
        raise ValueError("posterior_precision must be square")
    dimension = posterior_precision.shape[0]
    if information.shape != (dimension,) or prior_precision.shape != (dimension,):
        raise ValueError("information/prior precision dimensions do not match")
    if bool(torch.any(prior_precision <= 0.0)):
        raise ValueError("prior_precision must be positive")

    a0 = torch.as_tensor(
        variance_shape_prior,
        dtype=posterior_precision.dtype,
        device=posterior_precision.device,
    )
    b0 = torch.as_tensor(
        variance_scale_prior,
        dtype=posterior_precision.dtype,
        device=posterior_precision.device,
    )
    if bool(a0 <= 0.0) or bool(b0 <= 0.0):
        raise ValueError("inverse-gamma prior parameters must be positive")

    cholesky = torch.linalg.cholesky(posterior_precision)
    mean = torch.cholesky_solve(information[:, None], cholesky).squeeze(1)
    residual = _stable_nonnegative_quadratic(weighted_target_square, information, mean)
    shape = a0 + 0.5 * sample_count
    scale = b0 + 0.5 * residual
    logdet_posterior = 2.0 * torch.log(torch.diagonal(cholesky)).sum()
    logdet_prior = torch.log(prior_precision).sum()
    return (
        0.5 * sample_count * posterior_precision.new_tensor(math.log(2.0 * math.pi))
        + 0.5 * log_relative_variance_determinant
        - 0.5 * logdet_prior
        + 0.5 * logdet_posterior
        - a0 * torch.log(b0)
        + shape * torch.log(scale)
        - torch.lgamma(shape)
        + torch.lgamma(a0)
    )


def solve_static_posterior(
    posterior_precision: torch.Tensor,
    information: torch.Tensor,
    weighted_target_square: torch.Tensor,
    log_relative_variance_determinant: torch.Tensor,
    prior_precision: torch.Tensor,
    variance_shape_prior: torch.Tensor | float,
    variance_scale_prior: torch.Tensor | float,
    sample_count: int,
) -> StaticPosterior:
    negative_log_evidence = normal_inverse_gamma_negative_log_evidence(
        posterior_precision,
        information,
        weighted_target_square,
        log_relative_variance_determinant,
        prior_precision,
        variance_shape_prior,
        variance_scale_prior,
        sample_count,
    )
    cholesky = torch.linalg.cholesky(posterior_precision)
    mean = torch.cholesky_solve(information[:, None], cholesky).squeeze(1)
    a0 = torch.as_tensor(
        variance_shape_prior,
        dtype=posterior_precision.dtype,
        device=posterior_precision.device,
    )
    b0 = torch.as_tensor(
        variance_scale_prior,
        dtype=posterior_precision.dtype,
        device=posterior_precision.device,
    )
    residual = _stable_nonnegative_quadratic(weighted_target_square, information, mean)
    return StaticPosterior(
        mean=mean,
        precision_cholesky=cholesky,
        variance_shape=a0 + 0.5 * sample_count,
        variance_scale=b0 + 0.5 * residual,
        negative_log_evidence=negative_log_evidence,
    )


def static_predictive(
    design: torch.Tensor,
    relative_noise_std: torch.Tensor,
    posterior: StaticPosterior,
) -> PredictiveMoments:
    posterior.validate()
    if design.dim() != 2 or relative_noise_std.shape != (design.shape[0],):
        raise ValueError("invalid static predictive shapes")
    location = design @ posterior.mean
    whitened = torch.linalg.solve_triangular(
        posterior.precision_cholesky,
        design.T,
        upper=False,
    )
    leverage = whitened.square().sum(dim=0)
    relative_variance = relative_noise_std.square()
    joint = relative_variance + leverage
    df = 2.0 * posterior.variance_shape
    scale = torch.sqrt(
        ((posterior.variance_scale / posterior.variance_shape) * joint).clamp_min(
            torch.finfo(design.dtype).tiny
        )
    )
    expected_variance = posterior.variance_scale / (posterior.variance_shape - 1.0)
    aleatoric = expected_variance * relative_variance
    epistemic = expected_variance * leverage
    return PredictiveMoments(
        location,
        scale,
        df,
        epistemic,
        aleatoric,
        epistemic + aleatoric,
        leverage,
    )


def initial_dynamic_state(
    dimension: int,
    prior_precision: torch.Tensor | float,
    variance_shape_prior: torch.Tensor | float,
    variance_scale_prior: torch.Tensor | float,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> DynamicState:
    if dimension <= 0:
        raise ValueError("dimension must be positive")
    precision = torch.as_tensor(prior_precision, dtype=dtype, device=device)
    if precision.numel() == 1:
        precision = precision.expand(dimension)
    if precision.shape != (dimension,) or bool(torch.any(precision <= 0.0)):
        raise ValueError("prior_precision must be positive scalar or vector")
    state = DynamicState(
        mean=torch.zeros(dimension, dtype=dtype, device=device),
        covariance_scale=torch.diag(precision.reciprocal()),
        variance_shape=torch.as_tensor(
            variance_shape_prior, dtype=dtype, device=device
        ),
        variance_scale=torch.as_tensor(
            variance_scale_prior, dtype=dtype, device=device
        ),
    )
    state.validate(check_psd=True)
    return state


def _validate_dynamic_inputs(
    design: torch.Tensor,
    relative_noise_std: torch.Tensor,
    state: DynamicState,
) -> None:
    state.validate()
    if design.dim() != 1 or design.shape != state.mean.shape:
        raise ValueError("design has the wrong shape")
    if relative_noise_std.numel() != 1 or bool(relative_noise_std <= 0.0):
        raise ValueError("relative_noise_std must be one positive scalar")


def _prepared_dynamic_parameters(
    design: torch.Tensor,
    process_variance: torch.Tensor | float,
    covariance_jitter: float,
    transition_steps: torch.Tensor | float,
    variance_discount: torch.Tensor | float,
) -> tuple[torch.Tensor, torch.Tensor]:
    process = torch.as_tensor(
        process_variance, dtype=design.dtype, device=design.device
    )
    elapsed = torch.as_tensor(
        transition_steps, dtype=design.dtype, device=design.device
    ).reshape(())
    discount = torch.as_tensor(
        variance_discount, dtype=design.dtype, device=design.device
    ).reshape(())
    if (
        bool(process < 0.0)
        or bool(elapsed < 0.0)
        or bool(discount <= 0.0)
        or bool(discount > 1.0)
        or covariance_jitter < 0.0
    ):
        raise ValueError(
            "process variance, elapsed time, variance discount, and jitter are invalid"
        )
    transition_variance = process * elapsed + design.new_tensor(covariance_jitter)
    return (
        transition_variance,
        discount,
    )


def _dynamic_predict_prepared(
    design: torch.Tensor,
    relative_variance: torch.Tensor,
    state: DynamicState,
    transition_variance: torch.Tensor,
    discount: torch.Tensor,
) -> tuple[PredictiveMoments, DynamicPrior, torch.Tensor, torch.Tensor]:
    prior_shape = discount * state.variance_shape
    prior_scale = discount * state.variance_scale
    if bool(prior_shape <= 1.0):
        raise ValueError(
            "variance discount produced a predictive distribution without "
            "finite variance"
        )
    prior_covariance = state.covariance_scale.clone()
    prior_covariance.diagonal().add_(transition_variance)
    prior_covariance = prior_covariance + prior_covariance.T
    prior_covariance.mul_(0.5)
    projected = prior_covariance @ design
    quadratic = torch.dot(design, projected)
    leverage = quadratic.clamp_min(0.0)
    tiny = torch.finfo(design.dtype).tiny
    forecast_factor = (relative_variance + leverage).clamp_min(tiny)
    location = torch.dot(design, state.mean)
    df = 2.0 * prior_shape
    scale = torch.sqrt(
        (prior_scale / prior_shape * forecast_factor).clamp_min(tiny)
    )
    expected_variance = prior_scale / (prior_shape - 1.0)
    aleatoric = expected_variance * relative_variance
    epistemic = expected_variance * leverage
    return (
        PredictiveMoments(
            location,
            scale,
            df,
            epistemic,
            aleatoric,
            epistemic + aleatoric,
            leverage,
        ),
        DynamicPrior(prior_covariance, prior_shape, prior_scale),
        projected,
        quadratic,
    )


def dynamic_predict(
    design: torch.Tensor,
    relative_noise_std: torch.Tensor,
    state: DynamicState,
    process_variance: torch.Tensor | float,
    covariance_jitter: float = 0.0,
    transition_steps: torch.Tensor | float = 1.0,
    variance_discount: torch.Tensor | float = 1.0,
) -> tuple[PredictiveMoments, DynamicPrior]:
    """Exact one-step forecast for a beta-gamma variance-discount DLM.

    ``process_variance`` is defined per target horizon and is scaled by elapsed
    horizon units. Before each observation, the precision posterior evolves by
    the conjugate beta-gamma law, mapping ``Gamma(a, b)`` to
    ``Gamma(delta*a, delta*b)``. ``delta=1`` recovers a constant global
    variance; values below one preserve exact closed-form stochastic volatility
    and prevent the Student-t degrees of freedom from diverging.
    """
    _validate_dynamic_inputs(design, relative_noise_std, state)
    parameters = _prepared_dynamic_parameters(
        design,
        process_variance,
        covariance_jitter,
        transition_steps,
        variance_discount,
    )
    relative_variance = relative_noise_std.square().reshape(())
    predictive, prior, _, _ = _dynamic_predict_prepared(
        design,
        relative_variance,
        state,
        *parameters,
    )
    return predictive, prior


def _dynamic_update_prepared(
    design: torch.Tensor,
    relative_variance: torch.Tensor,
    target: torch.Tensor,
    state: DynamicState,
    transition_variance: torch.Tensor,
    discount: torch.Tensor,
    identity: torch.Tensor,
) -> tuple[PredictiveMoments, DynamicState]:
    predictive, prior, projected, quadratic = _dynamic_predict_prepared(
        design,
        relative_variance,
        state,
        transition_variance,
        discount,
    )
    prior_covariance = prior.covariance_scale
    tiny = torch.finfo(design.dtype).tiny
    forecast_factor = (relative_variance + quadratic).clamp_min(tiny)
    residual = target.reshape(()) - predictive.location
    gain = projected / forecast_factor
    mean = state.mean + gain * residual

    # Joseph form is algebraically identical to the rank-one covariance update
    # but preserves symmetry and positive semidefiniteness much better.
    correction = identity - torch.outer(gain, design)
    covariance = correction @ prior_covariance @ correction.T
    covariance.add_(relative_variance * torch.outer(gain, gain))
    covariance = covariance + covariance.T
    covariance.mul_(0.5)
    next_state = DynamicState(
        mean=mean,
        covariance_scale=covariance,
        variance_shape=prior.variance_shape + 0.5,
        variance_scale=prior.variance_scale + 0.5 * residual.square() / forecast_factor,
    )
    return predictive, next_state


def dynamic_update(
    design: torch.Tensor,
    relative_noise_std: torch.Tensor,
    target: torch.Tensor,
    state: DynamicState,
    process_variance: torch.Tensor | float,
    covariance_jitter: float = 0.0,
    transition_steps: torch.Tensor | float = 1.0,
    variance_discount: torch.Tensor | float = 1.0,
) -> tuple[PredictiveMoments, DynamicState]:
    _validate_dynamic_inputs(design, relative_noise_std, state)
    parameters = _prepared_dynamic_parameters(
        design,
        process_variance,
        covariance_jitter,
        transition_steps,
        variance_discount,
    )
    relative_variance = relative_noise_std.square().reshape(())
    identity = torch.eye(design.numel(), dtype=design.dtype, device=design.device)
    return _dynamic_update_prepared(
        design,
        relative_variance,
        target,
        state,
        *parameters,
        identity,
    )


def student_t_log_prob(
    location: torch.Tensor,
    scale: torch.Tensor,
    degrees_of_freedom: torch.Tensor | float,
    target: torch.Tensor,
) -> torch.Tensor:
    scalar_inputs = (
        location.dim() == 0
        and scale.dim() == 0
        and target.dim() == 0
        and (
            not isinstance(degrees_of_freedom, torch.Tensor)
            or degrees_of_freedom.dim() == 0
        )
    )
    if not scalar_inputs:
        location, scale, target = torch.broadcast_tensors(location, scale, target)
    scale = scale.clamp_min(torch.finfo(scale.dtype).tiny)
    if (
        isinstance(degrees_of_freedom, torch.Tensor)
        and degrees_of_freedom.dtype == location.dtype
        and degrees_of_freedom.device == location.device
    ):
        df = degrees_of_freedom
    else:
        df = torch.as_tensor(
            degrees_of_freedom,
            dtype=location.dtype,
            device=location.device,
        )
    squared = ((target - location) / scale).square()
    df_plus_one = df + 1.0
    return (
        torch.lgamma(df_plus_one / 2.0)
        - torch.lgamma(df / 2.0)
        - 0.5 * torch.log(df * torch.pi)
        - torch.log(scale)
        - 0.5 * df_plus_one * torch.log1p(squared / df)
    )


def student_t_nll(
    location: torch.Tensor,
    scale: torch.Tensor,
    degrees_of_freedom: torch.Tensor | float,
    target: torch.Tensor,
) -> torch.Tensor:
    return -student_t_log_prob(location, scale, degrees_of_freedom, target).mean()


def _student_t_sequence_nll(
    location: torch.Tensor,
    scale: torch.Tensor,
    degrees_of_freedom: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    log_prob = student_t_log_prob(location, scale, degrees_of_freedom, target)
    nll = location.new_zeros(())
    for index in range(log_prob.shape[0]):
        nll = nll - log_prob[index]
    return nll


def _transition_vector(
    design: torch.Tensor,
    transition_steps: torch.Tensor | None,
) -> torch.Tensor:
    if transition_steps is None:
        return torch.ones(design.shape[0], dtype=design.dtype, device=design.device)
    value = torch.as_tensor(
        transition_steps, dtype=design.dtype, device=design.device
    ).reshape(-1)
    if value.shape != (design.shape[0],) or bool(torch.any(value <= 0.0)):
        raise ValueError("transition_steps must be one positive value per row")
    return value


def _prepared_filter_parameters(
    design: torch.Tensor,
    process_variance: torch.Tensor | float,
    covariance_jitter: float,
    variance_discount: torch.Tensor | float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    process = torch.as_tensor(
        process_variance, dtype=design.dtype, device=design.device
    )
    discount = torch.as_tensor(
        variance_discount, dtype=design.dtype, device=design.device
    ).reshape(())
    if (
        bool(process < 0.0)
        or bool(discount <= 0.0)
        or bool(discount > 1.0)
        or covariance_jitter < 0.0
    ):
        raise ValueError(
            "process variance, elapsed time, variance discount, and jitter are invalid"
        )
    return (
        process,
        design.new_tensor(covariance_jitter),
        discount,
        torch.eye(design.shape[1], dtype=design.dtype, device=design.device),
    )


@torch.no_grad()
def _filter_no_grad(
    design: torch.Tensor,
    relative_noise_std: torch.Tensor,
    target: torch.Tensor,
    state: DynamicState,
    process_variance: torch.Tensor | float,
    covariance_jitter: float,
    transition_steps: torch.Tensor | None,
    variance_discount: torch.Tensor | float,
    *,
    collect_prediction: bool,
    compute_nll: bool,
) -> tuple[DynamicState, PredictiveMoments | None, torch.Tensor]:
    """Run the sequential filter without per-observation object overhead."""
    state.validate()
    if design.shape[1] != state.mean.shape[0]:
        raise ValueError("design has the wrong shape")
    if bool(torch.any(relative_noise_std <= 0.0)):
        raise ValueError("relative_noise_std must be positive")
    transitions = _transition_vector(design, transition_steps)
    process, jitter, discount, identity = _prepared_filter_parameters(
        design,
        process_variance,
        covariance_jitter,
        variance_discount,
    )
    transition_variance = process * transitions + jitter
    relative_variance = relative_noise_std.square()

    count = design.shape[0]
    tiny = torch.finfo(design.dtype).tiny
    if collect_prediction or compute_nll:
        locations = design.new_empty(count)
        scales = design.new_empty(count)
        dfs = design.new_empty(count)
        epistemic = design.new_empty(count)
        aleatoric = design.new_empty(count)
        total = design.new_empty(count)
        leverage = design.new_empty(count)
    else:
        locations = scales = dfs = epistemic = aleatoric = total = leverage = None

    mean = state.mean.clone()
    covariance = state.covariance_scale
    shape = state.variance_shape
    scale_parameter = state.variance_scale
    nll = design.new_zeros(())
    for index in range(count):
        design_i = design[index]
        prior_shape = discount * shape
        prior_scale = discount * scale_parameter
        if bool(prior_shape <= 1.0):
            raise ValueError(
                "variance discount produced a predictive distribution without "
                "finite variance"
            )
        prior_covariance = covariance.clone()
        prior_covariance.diagonal().add_(transition_variance[index])
        prior_covariance = prior_covariance + prior_covariance.T
        prior_covariance.mul_(0.5)
        projected = prior_covariance @ design_i
        quadratic = torch.dot(design_i, projected)
        relative_variance_i = relative_variance[index].reshape(())
        location = torch.dot(design_i, mean)
        if collect_prediction or compute_nll:
            leverage_i = quadratic.clamp_min(0.0)
            forecast_factor = (relative_variance_i + leverage_i).clamp_min(tiny)
            degrees_of_freedom = 2.0 * prior_shape
            predictive_scale = torch.sqrt(
                (prior_scale / prior_shape * forecast_factor).clamp_min(tiny)
            )
            expected_variance = prior_scale / (prior_shape - 1.0)
            aleatoric_i = expected_variance * relative_variance_i
            epistemic_i = expected_variance * leverage_i

        update_factor = (relative_variance_i + quadratic).clamp_min(tiny)
        residual = target[index].reshape(()) - location
        gain = projected / update_factor
        mean.add_(gain * residual)
        correction = identity - torch.outer(gain, design_i)
        covariance = correction @ prior_covariance @ correction.T
        covariance.add_(relative_variance_i * torch.outer(gain, gain))
        covariance = covariance + covariance.T
        covariance.mul_(0.5)
        shape = prior_shape + 0.5
        scale_parameter = prior_scale + 0.5 * residual.square() / update_factor

        if collect_prediction or compute_nll:
            locations[index] = location
            scales[index] = predictive_scale
            dfs[index] = degrees_of_freedom
        if collect_prediction:
            epistemic[index] = epistemic_i
            aleatoric[index] = aleatoric_i
            total[index] = epistemic_i + aleatoric_i
            leverage[index] = leverage_i
    if compute_nll:
        nll = _student_t_sequence_nll(locations, scales, dfs, target)

    prediction = None
    if collect_prediction:
        prediction = PredictiveMoments(
            locations,
            scales,
            dfs,
            epistemic,
            aleatoric,
            total,
            leverage,
        )
    return DynamicState(mean, covariance, shape, scale_parameter), prediction, nll


# The state recurrence stays strictly ordered; scripting removes Python dispatch
# while the prediction buffers keep the per-chunk likelihood batched.
@torch.jit.script
def _filter_nll_prepared(
    design: torch.Tensor,
    target: torch.Tensor,
    relative_variance: torch.Tensor,
    transition_variance: torch.Tensor,
    mean: torch.Tensor,
    covariance: torch.Tensor,
    shape: torch.Tensor,
    scale_parameter: torch.Tensor,
    discount: torch.Tensor,
    identity: torch.Tensor,
    tiny: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    locations = design.new_empty(target.shape)
    scales = design.new_empty(target.shape)
    degrees = design.new_empty(target.shape)
    for index in range(design.shape[0]):
        design_i = design[index]
        prior_shape = discount * shape
        prior_scale = discount * scale_parameter
        if bool(prior_shape <= 1.0):
            raise ValueError(
                "variance discount produced a predictive distribution without "
                "finite variance"
            )
        prior_covariance = covariance + transition_variance[index] * identity
        prior_covariance = 0.5 * (prior_covariance + prior_covariance.T)
        projected = prior_covariance @ design_i
        quadratic = torch.dot(design_i, projected)
        leverage = quadratic.clamp_min(0.0)
        relative_variance_i = relative_variance[index].reshape(())
        forecast_factor = (relative_variance_i + leverage).clamp_min(tiny)
        location = torch.dot(design_i, mean)
        degrees_of_freedom = 2.0 * prior_shape
        predictive_scale = torch.sqrt(
            (prior_scale / prior_shape * forecast_factor).clamp_min(tiny)
        )
        update_factor = (relative_variance_i + quadratic).clamp_min(
            tiny
        )
        residual = target[index].reshape(()) - location
        gain = projected / update_factor
        mean = mean + gain * residual
        correction = identity - torch.outer(gain, design_i)
        covariance = (
            correction @ prior_covariance @ correction.T
            + relative_variance_i * torch.outer(gain, gain)
        )
        covariance = 0.5 * (covariance + covariance.T)
        shape = prior_shape + 0.5
        scale_parameter = prior_scale + 0.5 * residual.square() / update_factor
        locations[index] = location
        scales[index] = predictive_scale
        degrees[index] = degrees_of_freedom
    return (
        mean,
        covariance,
        shape,
        scale_parameter,
        locations,
        scales,
        degrees,
    )


def filter_sequence(
    design: torch.Tensor,
    relative_noise_std: torch.Tensor,
    target: torch.Tensor,
    state: DynamicState,
    process_variance: torch.Tensor | float,
    covariance_jitter: float = 0.0,
    transition_steps: torch.Tensor | None = None,
    variance_discount: torch.Tensor | float = 1.0,
) -> tuple[PredictiveMoments, DynamicState, torch.Tensor]:
    """Exact prequential filter over one chronological, non-overlapping sequence."""
    if design.dim() != 2:
        raise ValueError("design must be [time, dimension]")
    if relative_noise_std.shape != (design.shape[0],) or target.shape != (
        design.shape[0],
    ):
        raise ValueError("sequence arrays have incompatible shapes")
    if not torch.is_grad_enabled():
        state, prediction, nll = _filter_no_grad(
            design,
            relative_noise_std,
            target,
            state,
            process_variance,
            covariance_jitter,
            transition_steps,
            variance_discount,
            collect_prediction=True,
            compute_nll=True,
        )
        if prediction is None:
            raise RuntimeError("filter did not produce predictions")
        return prediction, state, nll
    state.validate()
    transitions = _transition_vector(design, transition_steps)
    process, jitter, discount, identity = _prepared_filter_parameters(
        design,
        process_variance,
        covariance_jitter,
        variance_discount,
    )
    transition_variance = process * transitions + jitter
    relative_variance = relative_noise_std.square()
    if torch.is_grad_enabled():
        locations: list[torch.Tensor] | torch.Tensor = []
        scales: list[torch.Tensor] | torch.Tensor = []
        dfs: list[torch.Tensor] | torch.Tensor = []
        epistemic: list[torch.Tensor] | torch.Tensor = []
        aleatoric: list[torch.Tensor] | torch.Tensor = []
        total: list[torch.Tensor] | torch.Tensor = []
        leverage: list[torch.Tensor] | torch.Tensor = []
    else:
        locations = design.new_empty(design.shape[0])
        scales = design.new_empty(design.shape[0])
        dfs = design.new_empty(design.shape[0])
        epistemic = design.new_empty(design.shape[0])
        aleatoric = design.new_empty(design.shape[0])
        total = design.new_empty(design.shape[0])
        leverage = design.new_empty(design.shape[0])
    current = state
    for index in range(design.shape[0]):
        predictive, current = _dynamic_update_prepared(
            design[index],
            relative_variance[index],
            target[index],
            current,
            transition_variance[index],
            discount,
            identity,
        )
        if isinstance(locations, list):
            locations.append(predictive.location)
            scales.append(predictive.scale)
            dfs.append(predictive.degrees_of_freedom)
            epistemic.append(predictive.epistemic_variance)
            aleatoric.append(predictive.aleatoric_variance)
            total.append(predictive.total_variance)
            leverage.append(predictive.leverage)
        else:
            locations[index] = predictive.location
            scales[index] = predictive.scale
            dfs[index] = predictive.degrees_of_freedom
            epistemic[index] = predictive.epistemic_variance
            aleatoric[index] = predictive.aleatoric_variance
            total[index] = predictive.total_variance
            leverage[index] = predictive.leverage
    if isinstance(locations, list):
        prediction = PredictiveMoments(
            torch.stack(locations),
            torch.stack(scales),
            torch.stack(dfs),
            torch.stack(epistemic),
            torch.stack(aleatoric),
            torch.stack(total),
            torch.stack(leverage),
        )
    else:
        prediction = PredictiveMoments(
            locations,
            scales,
            dfs,
            epistemic,
            aleatoric,
            total,
            leverage,
        )
    nll = _student_t_sequence_nll(
        prediction.location,
        prediction.scale,
        prediction.degrees_of_freedom,
        target,
    )
    return prediction, current, nll


def filter_nll(
    design: torch.Tensor,
    relative_noise_std: torch.Tensor,
    target: torch.Tensor,
    state: DynamicState,
    process_variance: torch.Tensor | float,
    covariance_jitter: float = 0.0,
    transition_steps: torch.Tensor | None = None,
    variance_discount: torch.Tensor | float = 1.0,
) -> tuple[DynamicState, torch.Tensor]:
    """Memory-minimal exact filter used by prequential evidence training."""
    if design.dim() != 2:
        raise ValueError("design must be [time, dimension]")
    if relative_noise_std.shape != (design.shape[0],) or target.shape != (
        design.shape[0],
    ):
        raise ValueError("sequence arrays have incompatible shapes")
    if not torch.is_grad_enabled():
        state, _, nll = _filter_no_grad(
            design,
            relative_noise_std,
            target,
            state,
            process_variance,
            covariance_jitter,
            transition_steps,
            variance_discount,
            collect_prediction=False,
            compute_nll=True,
        )
        return state, nll
    state.validate()
    transitions = _transition_vector(design, transition_steps)
    process, jitter, discount, identity = _prepared_filter_parameters(
        design,
        process_variance,
        covariance_jitter,
        variance_discount,
    )
    relative_variance = relative_noise_std.square()
    transition_variance = process * transitions + jitter
    if design.shape[0] == 0:
        return state, design.new_zeros(())
    if bool(discount * state.variance_shape <= 1.0):
        raise ValueError(
            "variance discount produced a predictive distribution without "
            "finite variance"
        )
    (
        mean,
        covariance,
        shape,
        scale_parameter,
        locations,
        scales,
        degrees,
    ) = _filter_nll_prepared(
        design,
        target,
        relative_variance,
        transition_variance,
        state.mean,
        state.covariance_scale,
        state.variance_shape,
        state.variance_scale,
        discount,
        identity,
        torch.finfo(design.dtype).tiny,
    )
    log_prob = student_t_log_prob(locations, scales, degrees, target)
    nll = -torch.cumsum(log_prob, dim=0)[-1]
    return DynamicState(mean, covariance, shape, scale_parameter), nll


def _log_beta(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)


def _beta_continued_fraction(
    a: torch.Tensor,
    b: torch.Tensor,
    x: torch.Tensor,
    iterations: int = 96,
    log_beta: torch.Tensor | None = None,
) -> torch.Tensor:
    tiny = torch.full_like(x, torch.finfo(x.dtype).tiny)
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = torch.ones_like(x)
    d = 1.0 - qab * x / qap
    d = torch.where(d.abs() < tiny, tiny, d).reciprocal()
    h = d
    for index in range(1, iterations + 1):
        twice = 2 * index
        coefficient = index * (b - index) * x / ((qam + twice) * (a + twice))
        d = 1.0 + coefficient * d
        d = torch.where(d.abs() < tiny, tiny, d)
        c = 1.0 + coefficient / c
        c = torch.where(c.abs() < tiny, tiny, c)
        d = d.reciprocal()
        h = h * d * c
        coefficient = -((a + index) * (qab + index) * x / ((a + twice) * (qap + twice)))
        d = 1.0 + coefficient * d
        d = torch.where(d.abs() < tiny, tiny, d)
        c = 1.0 + coefficient / c
        c = torch.where(c.abs() < tiny, tiny, c)
        d = d.reciprocal()
        h = h * d * c
    if log_beta is None:
        log_beta = _log_beta(a, b)
    log_front = a * torch.log(x) + b * torch.log1p(-x) - torch.log(a) - log_beta
    return torch.exp(log_front) * h


def student_t_cdf(
    value: torch.Tensor,
    degrees_of_freedom: torch.Tensor | float,
) -> torch.Tensor:
    df = torch.as_tensor(degrees_of_freedom, dtype=value.dtype, device=value.device)
    if bool(torch.any(df <= 0.0)):
        raise ValueError("degrees_of_freedom must be positive")
    clipped = value.clamp(-12.0, 12.0)
    normal_cdf = 0.5 * (1.0 + torch.erf(value / torch.sqrt(value.new_tensor(2.0))))
    normal_pdf = torch.exp(-0.5 * clipped.square()) / torch.sqrt(
        value.new_tensor(2.0 * torch.pi)
    )
    correction = (clipped.pow(3) + clipped) * normal_pdf / (4.0 * df)
    correction = torch.where(
        value.abs() < 12.0, correction, torch.zeros_like(correction)
    )
    asymptotic = normal_cdf - correction

    # The incomplete-beta continued fraction remains substantially more
    # accurate than the first-order Gaussian expansion in float64 well beyond
    # df=1000.  Float32 loses useful beta-function precision much earlier.
    # Select the branch by dtype rather than imposing the weakest dtype's
    # threshold on all callers.
    asymptotic_threshold = (
        1_000.0
        if value.dtype in (torch.float16, torch.bfloat16, torch.float32)
        else 1_000_000.0
    )
    use_asymptotic = df > asymptotic_threshold
    stable = torch.where(use_asymptotic, clipped, value)
    denominator = df + stable.square()
    x = df / denominator
    a = df / 2.0
    b = torch.as_tensor(0.5, dtype=value.dtype, device=value.device)
    if df.numel() > 1 and not df.requires_grad:
        distinct_df, inverse = torch.unique(
            df.reshape(-1), sorted=False, return_inverse=True
        )
        log_beta = _log_beta(distinct_df / 2.0, b)[inverse].reshape(df.shape)
    else:
        log_beta = _log_beta(a, b)
    pivot = (a + 1.0) / (a + b + 2.0)
    complement = x >= pivot
    finfo = torch.finfo(value.dtype)
    direct = x.clamp(finfo.tiny, 1.0 - finfo.eps)
    flipped = (stable.square() / denominator).clamp(finfo.tiny, 1.0 - finfo.eps)
    x_argument = torch.where(complement, flipped, direct)
    a_argument = torch.where(complement, b, a)
    b_argument = torch.where(complement, a, b)
    fraction = _beta_continued_fraction(
        a_argument,
        b_argument,
        x_argument,
        iterations=128 if value.dtype == torch.float64 else 64,
        log_beta=log_beta,
    )
    regularized = torch.where(complement, 1.0 - fraction, fraction)
    regular = torch.where(
        stable > 0.0,
        1.0 - 0.5 * regularized,
        0.5 * regularized,
    )
    log_density_zero = -log_beta - 0.5 * torch.log(df)
    central = 0.5 + stable * torch.exp(log_density_zero)
    regular = torch.where(stable.abs() < 1e-4, central, regular)
    result = torch.where(use_asymptotic, asymptotic, regular).clamp(0.0, 1.0)
    return torch.where(value == 0.0, value.new_tensor(0.5), result)


def probability_positive(
    location: torch.Tensor,
    predictive_scale: torch.Tensor,
    degrees_of_freedom: torch.Tensor | float,
) -> torch.Tensor:
    standardized = location / predictive_scale.clamp_min(
        torch.finfo(predictive_scale.dtype).tiny
    )
    probability = student_t_cdf(standardized, degrees_of_freedom)
    return _EPS_PROBABILITY + (1.0 - 2.0 * _EPS_PROBABILITY) * probability


def student_t_quantile(probability: float, degrees_of_freedom: float) -> float:
    if not 0.0 < probability < 1.0:
        raise ValueError("probability must be strictly between zero and one")
    if degrees_of_freedom <= 0.0:
        raise ValueError("degrees_of_freedom must be positive")
    from scipy.stats import t

    return float(t.ppf(probability, degrees_of_freedom))


def student_t_crps_numpy(
    location: np.ndarray,
    scale: np.ndarray,
    degrees_of_freedom: np.ndarray | float,
    target: np.ndarray,
) -> np.ndarray:
    from scipy.special import beta
    from scipy.stats import t

    location = np.asarray(location, dtype=np.float64)
    scale = np.asarray(scale, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    df = np.asarray(degrees_of_freedom, dtype=np.float64)
    if np.any(scale <= 0.0) or np.any(df <= 1.0):
        raise ValueError("scale > 0 and degrees_of_freedom > 1 required")
    z = (target - location) / scale
    cdf = t.cdf(z, df=df)
    density = t.pdf(z, df=df)
    constant = (
        2.0 * np.sqrt(df) / (df - 1.0) * beta(0.5, df - 0.5) / beta(0.5, df / 2.0) ** 2
    )
    return scale * (
        z * (2.0 * cdf - 1.0) + 2.0 * density * (df + z**2) / (df - 1.0) - constant
    )
