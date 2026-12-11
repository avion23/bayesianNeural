"""Analytical Gaussian scores, Stein-Weierstrass moments, and quadrature primitives."""

from __future__ import annotations

import math
from typing import Literal, overload

import numpy as np
import torch
from scipy.special import erf, ndtri

_PI_OVER_8 = math.pi / 8.0
_INV_SQRT_2 = 1.0 / math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_TWO_INV_SQRT_2PI = 2.0 * _INV_SQRT_2PI
_INV_SQRT_PI = 1.0 / math.sqrt(math.pi)
_LOG_2PI = math.log(2.0 * math.pi)

# Exact 11-node and 7-node Gauss-Hermite rules transformed to standard normal Z ~ N(0, 1).
_GH11_X, _GH11_W = np.polynomial.hermite.hermgauss(11)
_GH11_Z_TUPLE = tuple(float(v * math.sqrt(2.0)) for v in _GH11_X)
_GH11_PROB_TUPLE = tuple(float(w / math.sqrt(math.pi)) for w in _GH11_W)
_GH11_CACHE: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}

_GH7_X, _GH7_W = np.polynomial.hermite.hermgauss(7)
_GH7_Z_TUPLE = tuple(float(v * math.sqrt(2.0)) for v in _GH7_X)
_GH7_PROB_TUPLE = tuple(float(w / math.sqrt(math.pi)) for w in _GH7_W)
_GH7_CACHE: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}


def _gh_standard_normal_rule(
    nodes: int, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    cache = _GH11_CACHE if nodes == 11 else _GH7_CACHE
    key = (device, dtype)
    cached = cache.get(key)
    if cached is not None:
        return cached
    z_src = _GH11_Z_TUPLE if nodes == 11 else _GH7_Z_TUPLE
    w_src = _GH11_PROB_TUPLE if nodes == 11 else _GH7_PROB_TUPLE
    # Construct cached quadrature nodes outside inference_mode so autograd training
    # never inherits inference tensors when model.predict() runs first.
    with torch.inference_mode(False):
        pair = (
            torch.tensor(z_src, device=device, dtype=dtype),
            torch.tensor(w_src, device=device, dtype=dtype),
        )
    cache[key] = pair
    return pair


def _safe_sqrt(variance: torch.Tensor) -> torch.Tensor:
    """Zero-preserving square root with finite zero derivative at variance == 0."""
    clamped = variance.clamp_min(0.0)
    return torch.where(clamped > 0.0, clamped.clamp_min(1.0e-24).sqrt(), torch.zeros_like(clamped))


def inverse_softplus(value: float) -> float:
    if value <= 0.0:
        raise ValueError("inverse_softplus requires a positive value")
    return value if value > 20.0 else math.log(math.expm1(value))


def spiegelhalter_sigmoid_moments(
    mean: torch.Tensor,
    variance: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Analytical probit E[sigmoid(X)] and Var[sigmoid(X)] for X ~ N(mean, variance)."""
    clamped_var = variance.clamp_min(0.0)
    scale = torch.rsqrt(1.0 + _PI_OVER_8 * clamped_var)
    e_sig = torch.sigmoid(mean * scale)
    var_sig = (e_sig * (1.0 - e_sig) * (1.0 - scale)).clamp_min(0.0)
    return e_sig, var_sig


def spiegelhalter_sigmoid_moment(
    mean: torch.Tensor,
    variance: torch.Tensor,
) -> torch.Tensor:
    """Analytical probit-approximated E[sigmoid(X)] for X ~ N(mean, variance)."""
    return spiegelhalter_sigmoid_moments(mean, variance)[0]


@overload
def lognormal_aleatoric_moments(
    raw_mean: torch.Tensor,
    raw_variance: torch.Tensor,
    *,
    log_min: float,
    log_range: float,
    variance_floor: float,
    return_var_log_var: Literal[True],
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def lognormal_aleatoric_moments(
    raw_mean: torch.Tensor,
    raw_variance: torch.Tensor,
    *,
    log_min: float,
    log_range: float,
    variance_floor: float,
    return_var_log_var: Literal[False] = False,
) -> tuple[torch.Tensor, None]: ...


def lognormal_aleatoric_moments(
    raw_mean: torch.Tensor,
    raw_variance: torch.Tensor,
    *,
    log_min: float,
    log_range: float,
    variance_floor: float,
    return_var_log_var: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact 11-node Gauss-Hermite E[sigma_ale^2] and optional Var[log sigma_ale^2].

    Guarantees first-order stochastic-dominance monotonicity in ``raw_mean`` and
    strict upper bound ``variance_floor + exp(log_min + log_range)`` for all variances.
    """
    raw_mean, raw_variance = torch.broadcast_tensors(raw_mean, raw_variance)
    z_nodes, w_nodes = _gh_standard_normal_rule(11, raw_mean.device, raw_mean.dtype)
    std = _safe_sqrt(raw_variance).unsqueeze(-1)
    sig = torch.sigmoid(raw_mean.unsqueeze(-1) + std * z_nodes)
    aleatoric = (
        torch.matmul(torch.exp(log_range * sig), w_nodes) * math.exp(log_min) + variance_floor
    )
    if not return_var_log_var:
        return aleatoric, None
    mean_sig = torch.matmul(sig, w_nodes).unsqueeze(-1)
    var_log_var = (log_range * log_range) * torch.matmul((sig - mean_sig).square(), w_nodes)
    return aleatoric, var_log_var.clamp_min(0.0)


def _npn_core(
    mean: torch.Tensor,
    variance: torch.Tensor,
    r: float,
    q: float,
    tau: float,
    alpha: float = 0.0,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    stable_mean = mean.clamp(-1.0e10, 1.0e10)
    clamped_var = variance.clamp_min(0.0)
    if tau != 1.0:
        tau_variance = tau * clamped_var
        tau_mean_sq = tau * stable_mean.square()
    else:
        tau_variance = clamped_var
        tau_mean_sq = stable_mean.square()

    d1 = 1.0 + tau_variance
    inv_one = d1.reciprocal()
    denominator_two = 1.0 + 2.0 * tau_variance
    inv_two = denominator_two.reciprocal()

    mu_sq_over_d_notau = stable_mean.square() * inv_one
    e_1d = torch.rsqrt(d1) * torch.exp(-0.5 * tau_mean_sq * inv_one)
    expected_exp = q * e_1d
    output_mean = r - expected_exp

    log_ratio = (
        0.5 * torch.log1p(tau_variance.square() * inv_two)
        + (tau_mean_sq * inv_one) * tau_variance * inv_two
    )
    # Overflow-free second moment factor: (q^2 / sqrt(d2)) * exp(-tau * mu^2 / d2) <= q^2.
    second_factor = (q * q) * torch.rsqrt(denominator_two) * torch.exp(-tau_mean_sq * inv_two)
    output_variance = (second_factor * (-torch.expm1(-log_ratio))).clamp_min(0.0)
    if alpha != 0.0:
        # Exact Stein's Lemma cross-covariance: Cov(Z, v(Z)) = Var(Z) * E[v'(Z)].
        e_vprime = (tau * stable_mean if tau != 1.0 else stable_mean) * inv_one * expected_exp
        output_mean = output_mean + alpha * stable_mean
        output_variance = (
            output_variance + (alpha * alpha) * clamped_var + (2.0 * alpha) * clamped_var * e_vprime
        ).clamp_min(0.0)
    return (
        output_mean,
        output_variance,
        log_ratio,
        stable_mean,
        clamped_var,
        d1,
        inv_one,
        mu_sq_over_d_notau,
        e_1d,
    )


def npn_moments(
    mean: torch.Tensor,
    variance: torch.Tensor | None,
    *,
    r: float = 1.0,
    q: float = 2.0,
    tau: float = 1.0,
    alpha: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Propagate Gaussian moments through f(x) = alpha*x + r - q*exp(-tau*x^2/2)."""
    if q <= 0.0 or tau <= 0.0:
        raise ValueError("q and tau must be positive")
    if not math.isfinite(alpha):
        raise ValueError("alpha must be finite")
    if variance is None:
        stable_mean = mean.clamp(-1.0e10, 1.0e10)
        sq = stable_mean.square()
        exponent = (-0.5 * tau) * sq if tau != 1.0 else -0.5 * sq
        out = r - q * torch.exp(exponent)
        if alpha != 0.0:
            out = out + alpha * stable_mean
        return out, torch.zeros_like(mean)
    out_mean, out_var, *_ = _npn_core(
        mean,
        variance,
        float(r),
        float(q),
        float(tau),
        float(alpha),
    )
    return out_mean, out_var


def npn_moments_and_offdiag_utri(
    mean: torch.Tensor,
    diag_variance: torch.Tensor,
    cov_z_utri: torch.Tensor,
    idx_i: torch.Tensor,
    idx_j: torch.Tensor,
    *,
    r: float = 1.0,
    q: float = 2.0,
    tau: float = 1.0,
    alpha: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused 1D Stein-Weierstrass moments and upper-triangular off-diagonal covariances."""
    out_mean, out_var, _, stable_mean, v, d, inv_d, mu_sq_over_d, e_1d = _npn_core(
        mean,
        diag_variance,
        float(r),
        float(q),
        float(tau),
        float(alpha),
    )
    d_i = d[:, idx_i]
    d_j = d[:, idx_j]
    d_prod = d_i * d_j
    max_c_sq = v[:, idx_i] * v[:, idx_j]
    if tau != 1.0:
        tau_c = tau * cov_z_utri
        tau_c_sq = torch.minimum(tau_c.square(), (tau * tau) * max_c_sq)
        half_tau = 0.5 * tau
    else:
        tau_c = cov_z_utri
        tau_c_sq = torch.minimum(tau_c.square(), max_c_sq)
        half_tau = 0.5
    ratio_c = (tau_c_sq / d_prod).clamp(max=1.0 - 1e-7)
    det = (d_prod - tau_c_sq).clamp_min(1.0)

    mu_prod = stable_mean[:, idx_i] * stable_mean[:, idx_j]
    mu_sq_sum = mu_sq_over_d[:, idx_i] + mu_sq_over_d[:, idx_j]
    delta = (
        -0.5 * torch.log1p(-ratio_c)
        + (half_tau / det) * (2.0 * tau_c * mu_prod - tau_c_sq * mu_sq_sum)
    ).clamp(max=40.0)

    cov_utri = (q * q) * (e_1d[:, idx_i] * e_1d[:, idx_j]) * torch.expm1(delta)
    if alpha != 0.0:
        e_vprime = ((q * tau) if tau != 1.0 else q) * stable_mean * inv_d * e_1d
        cov_utri = (
            cov_utri
            + (alpha * alpha) * cov_z_utri
            + alpha * cov_z_utri * (e_vprime[:, idx_i] + e_vprime[:, idx_j])
        )
    return out_mean, out_var, cov_utri


def npn_offdiag_covariance(
    mean: torch.Tensor,
    diag_variance: torch.Tensor,
    covariance: torch.Tensor,
    *,
    q: float = 2.0,
    tau: float = 1.0,
    alpha: float = 0.0,
) -> torch.Tensor:
    """Exact bivariate Weierstrass + Stein off-diagonal Cov(f(Z_i), f(Z_j))."""
    if q <= 0.0 or tau <= 0.0:
        raise ValueError("q and tau must be positive")
    if not math.isfinite(alpha):
        raise ValueError("alpha must be finite")
    stable_mean = mean.clamp(-1.0e10, 1.0e10)
    v = diag_variance.clamp_min(0.0)
    d = 1.0 + tau * v
    inv_d = d.reciprocal()
    mu_sq_over_d = stable_mean.square() * inv_d
    e_1d = torch.rsqrt(d) * torch.exp(-0.5 * tau * mu_sq_over_d)

    d_prod = d.unsqueeze(-1) * d.unsqueeze(-2)
    max_c_sq = v.unsqueeze(-1) * v.unsqueeze(-2)
    tau_c = tau * covariance
    tau_c_sq = torch.minimum(tau_c.square(), (tau * tau) * max_c_sq)
    ratio_c = (tau_c_sq / d_prod).clamp(max=1.0 - 1e-7)
    det = (d_prod - tau_c_sq).clamp_min(1.0)

    mu_prod = stable_mean.unsqueeze(-1) * stable_mean.unsqueeze(-2)
    mu_sq_sum = mu_sq_over_d.unsqueeze(-1) + mu_sq_over_d.unsqueeze(-2)
    delta = (
        -0.5 * torch.log1p(-ratio_c)
        + (0.5 * tau / det) * (2.0 * tau_c * mu_prod - tau_c_sq * mu_sq_sum)
    ).clamp(max=40.0)

    cov_h = (q * q) * (e_1d.unsqueeze(-1) * e_1d.unsqueeze(-2)) * torch.expm1(delta)
    width = mean.shape[-1]
    offdiag_mask = 1.0 - torch.eye(width, device=mean.device, dtype=mean.dtype)
    cov_off = cov_h * offdiag_mask
    if alpha != 0.0:
        # Bivariate Stein's Lemma: Cov(Z_i, v(Z_j)) = C_ij * E[v'(Z_j)].
        e_vprime = (q * tau) * stable_mean * inv_d * e_1d
        c_off = covariance * offdiag_mask
        cov_off = (
            cov_off
            + (alpha * alpha) * c_off
            + alpha * c_off * (e_vprime.unsqueeze(-1) + e_vprime.unsqueeze(-2))
        )
    return cov_off


def npn_moments_diagnostic(
    mean: torch.Tensor,
    variance: torch.Tensor,
    *,
    r: float = 1.0,
    q: float = 2.0,
    tau: float = 1.0,
    alpha: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
    """Compute :func:`npn_moments` and count numerical guard activations."""
    if q <= 0.0 or tau <= 0.0:
        raise ValueError("q and tau must be positive")
    if not math.isfinite(alpha):
        raise ValueError("alpha must be finite")
    out_mean, out_var, log_ratio, *_ = _npn_core(
        mean,
        variance,
        float(r),
        float(q),
        float(tau),
        float(alpha),
    )
    with torch.no_grad():
        stats = {
            "mean_outside_guard": int((mean.abs() > 1.0e10).sum()),
            "variance_clamped_from_below": int((variance < 0.0).sum()),
            "log_ratio_clamped": int((log_ratio < 0.0).sum()),
        }
    return out_mean, out_var, stats


def gaussian_log_prob(
    mean: torch.Tensor,
    variance: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Elementwise log density for N(mean, variance)."""
    mean, variance, target = torch.broadcast_tensors(mean, variance, target)
    variance = variance.clamp_min(torch.finfo(variance.dtype).tiny)
    return -0.5 * (_LOG_2PI + torch.log(variance) + (target - mean).square() / variance)


def gaussian_nll(
    mean: torch.Tensor,
    variance: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Mean Gaussian negative log likelihood."""
    return -gaussian_log_prob(mean, variance, target).mean()


def elbo_gaussian_nll(
    mean: torch.Tensor,
    aleatoric_variance: torch.Tensor,
    epistemic_variance: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Moment-matched variational expected Gaussian NLL using E_q[sigma_ale^2]."""
    mean, aleatoric_variance, epistemic_variance, target = torch.broadcast_tensors(
        mean, aleatoric_variance, epistemic_variance, target
    )
    safe_aleatoric = aleatoric_variance.clamp_min(torch.finfo(aleatoric_variance.dtype).tiny)
    safe_epistemic = epistemic_variance.clamp_min(0.0)
    return (
        0.5
        * (
            _LOG_2PI
            + torch.log(safe_aleatoric)
            + ((target - mean).square() + safe_epistemic) / safe_aleatoric
        ).mean()
    )


def predictive_gaussian_nll(
    mean: torch.Tensor,
    aleatoric_variance: torch.Tensor,
    epistemic_variance: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Predictive Gaussian NLL on total variance ``aleatoric + epistemic``."""
    mean, aleatoric_variance, epistemic_variance, target = torch.broadcast_tensors(
        mean, aleatoric_variance, epistemic_variance, target
    )
    tiny = torch.finfo(aleatoric_variance.dtype).tiny
    total_variance = aleatoric_variance.clamp_min(tiny) + epistemic_variance.clamp_min(0.0)
    return gaussian_nll(mean, total_variance, target)


def predictive_student_t_nll_loss(
    mean: torch.Tensor,
    aleatoric_variance: torch.Tensor,
    epistemic_variance: torch.Tensor,
    target: torch.Tensor,
    *,
    df: float = 4.5,
) -> torch.Tensor:
    """Variance-matched predictive Student-t NLL on total variance ``aleatoric + epistemic``."""
    if not math.isfinite(df) or df <= 2.0:
        raise ValueError("Student-t df must be finite and strictly greater than 2")
    mean, aleatoric_variance, epistemic_variance, target = torch.broadcast_tensors(
        mean, aleatoric_variance, epistemic_variance, target
    )
    tiny = torch.finfo(aleatoric_variance.dtype).tiny
    total_variance = aleatoric_variance.clamp_min(tiny) + epistemic_variance.clamp_min(0.0)
    scale_sq = ((df - 2.0) / df) * total_variance
    diff_sq = (target - mean).square()
    log_norm = math.lgamma(0.5 * (df + 1.0)) - math.lgamma(0.5 * df) - 0.5 * math.log(math.pi * df)
    return (
        -log_norm
        + 0.5 * torch.log(scale_sq)
        + 0.5 * (df + 1.0) * torch.log1p(diff_sq / (df * scale_sq))
    ).mean()


def hybrid_gaussian_elbo_nll(
    mean: torch.Tensor,
    aleatoric_variance: torch.Tensor,
    epistemic_variance: torch.Tensor,
    target: torch.Tensor,
    *,
    elbo_weight: float = 0.5,
) -> torch.Tensor:
    """Convex combination of predictive Gaussian NLL and moment-matched ELBO Gaussian NLL."""
    if not math.isfinite(elbo_weight) or not 0.0 <= elbo_weight <= 1.0:
        raise ValueError("elbo_weight must be finite and in [0, 1]")
    if elbo_weight == 0.0:
        return predictive_gaussian_nll(mean, aleatoric_variance, epistemic_variance, target)
    if elbo_weight == 1.0:
        return elbo_gaussian_nll(mean, aleatoric_variance, epistemic_variance, target)
    pred = predictive_gaussian_nll(mean, aleatoric_variance, epistemic_variance, target)
    elbo = elbo_gaussian_nll(mean, aleatoric_variance, epistemic_variance, target)
    return (1.0 - elbo_weight) * pred + elbo_weight * elbo


def predictive_nll_crps_hybrid(
    mean: torch.Tensor,
    aleatoric_variance: torch.Tensor,
    epistemic_variance: torch.Tensor,
    target: torch.Tensor,
    *,
    crps_weight: float = 0.5,
) -> torch.Tensor:
    """Convex combination of predictive Gaussian NLL and closed-form ELBO Gaussian CRPS."""
    if not math.isfinite(crps_weight) or not 0.0 <= crps_weight <= 1.0:
        raise ValueError("crps_weight must be finite and in [0, 1]")
    if crps_weight == 0.0:
        return predictive_gaussian_nll(mean, aleatoric_variance, epistemic_variance, target)
    if crps_weight == 1.0:
        return elbo_gaussian_crps(mean, aleatoric_variance, epistemic_variance, target)
    pred = predictive_gaussian_nll(mean, aleatoric_variance, epistemic_variance, target)
    crps = elbo_gaussian_crps(mean, aleatoric_variance, epistemic_variance, target)
    return (1.0 - crps_weight) * pred + crps_weight * crps


def predictive_qlike_penalty(
    mean: torch.Tensor,
    variance: torch.Tensor,
    target: torch.Tensor,
    *,
    residual_sq_floor: float = 1.0e-8,
) -> torch.Tensor:
    """Mean heteroscedastic QLIKE ``E[e^2 / v - log(e^2 / v) - 1]`` with detached residual."""
    if not math.isfinite(residual_sq_floor) or residual_sq_floor <= 0.0:
        raise ValueError("residual_sq_floor must be positive and finite")
    mean, variance, target = torch.broadcast_tensors(mean, variance, target)
    safe_var = variance.clamp_min(torch.finfo(variance.dtype).tiny)
    err_sq = (target - mean).detach().square().clamp_min(residual_sq_floor)
    ratio = err_sq / safe_var
    return (ratio - torch.log(ratio) - 1.0).mean()


def gaussian_kl_divergence(
    weight_mu: torch.Tensor,
    weight_std: torch.Tensor,
    bias_mu: torch.Tensor,
    bias_std: torch.Tensor,
    log_prior_var: torch.Tensor,
    inv_prior_var: torch.Tensor,
    log_bias_prior_var: torch.Tensor,
    inv_bias_prior_var: torch.Tensor,
    *,
    weight_prior_mean: torch.Tensor | None = None,
    free_bits_per_neuron: float = 0.0,
) -> torch.Tensor:
    """Diagonal Gaussian KL with optional per-output-neuron Free-Bits floor."""
    if not math.isfinite(free_bits_per_neuron) or free_bits_per_neuron < 0.0:
        raise ValueError("free_bits_per_neuron must be non-negative and finite")
    weight_diff = weight_mu - weight_prior_mean if weight_prior_mean is not None else weight_mu
    kl_weight = 0.5 * (
        log_prior_var
        - 2.0 * torch.log(weight_std)
        + (weight_std.square() + weight_diff.square()) * inv_prior_var
        - 1.0
    )
    kl_bias = 0.5 * (
        log_bias_prior_var
        - 2.0 * torch.log(bias_std)
        + (bias_std.square() + bias_mu.square()) * inv_bias_prior_var
        - 1.0
    )
    if free_bits_per_neuron <= 0.0:
        return kl_weight.sum() + kl_bias.sum()
    kl_neuron = kl_weight.sum(dim=-1) + kl_bias
    return kl_neuron.clamp_min(free_bits_per_neuron).sum()


def elbo_gaussian_crps(
    mean: torch.Tensor,
    aleatoric_variance: torch.Tensor,
    epistemic_variance: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Exact closed-form E_q[CRPS(N(mu_w, sigma_ale^2), y)], linear O(|y - mu|) in tails."""
    mean, aleatoric_variance, epistemic_variance, target = torch.broadcast_tensors(
        mean, aleatoric_variance, epistemic_variance, target
    )
    tiny = torch.finfo(aleatoric_variance.dtype).tiny
    safe_ale = aleatoric_variance.clamp_min(tiny)
    safe_tot = safe_ale + epistemic_variance.clamp_min(0.0)
    ale_std = torch.sqrt(safe_ale)
    tot_std = torch.sqrt(safe_tot)
    z = (target - mean) / tot_std
    crps_tot = tot_std * (
        z * torch.erf(z * _INV_SQRT_2)
        + _TWO_INV_SQRT_2PI * torch.exp(-0.5 * z.square())
        - _INV_SQRT_PI
    )
    return (crps_tot + _INV_SQRT_PI * (tot_std - ale_std)).mean()


def elbo_student_t_nll(
    mean: torch.Tensor,
    aleatoric_variance: torch.Tensor,
    epistemic_variance: torch.Tensor,
    target: torch.Tensor,
    *,
    df: float = 4.5,
) -> torch.Tensor:
    """Variance-matched 7-node Gauss-Hermite variational expected Student-t NLL."""
    if not math.isfinite(df) or df <= 2.0:
        raise ValueError("Student-t df must be finite and strictly greater than 2")
    mean, aleatoric_variance, epistemic_variance, target = torch.broadcast_tensors(
        mean, aleatoric_variance, epistemic_variance, target
    )
    tiny = torch.finfo(aleatoric_variance.dtype).tiny
    scale_sq = ((df - 2.0) / df) * aleatoric_variance.clamp_min(tiny)
    z_nodes, w_nodes = _gh_standard_normal_rule(7, mean.device, mean.dtype)
    epi_std = _safe_sqrt(epistemic_variance).unsqueeze(-1)
    mu_nodes = mean.unsqueeze(-1) + epi_std * z_nodes
    diff_sq = (target.unsqueeze(-1) - mu_nodes).square()
    log_norm = math.lgamma(0.5 * (df + 1.0)) - math.lgamma(0.5 * df) - 0.5 * math.log(math.pi * df)
    gh_term = torch.matmul(torch.log1p(diff_sq / (df * scale_sq).unsqueeze(-1)), w_nodes)
    return (-log_norm + 0.5 * torch.log(scale_sq) + 0.5 * (df + 1.0) * gh_term).mean()


def gaussian_crps(
    mean: torch.Tensor,
    standard_deviation: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Elementwise analytical CRPS for N(mean, standard_deviation^2)."""
    mean, standard_deviation, target = torch.broadcast_tensors(mean, standard_deviation, target)
    standard_deviation = standard_deviation.clamp_min(torch.finfo(standard_deviation.dtype).tiny)
    z = (target - mean) / standard_deviation
    return standard_deviation * (
        z * torch.erf(z * _INV_SQRT_2)
        + _TWO_INV_SQRT_2PI * torch.exp(-0.5 * z.square())
        - _INV_SQRT_PI
    )


def gaussian_crps_numpy(
    mean: np.ndarray,
    standard_deviation: np.ndarray,
    target: np.ndarray,
) -> np.ndarray:
    """Elementwise Gaussian CRPS as a contiguous float64 NumPy array."""
    mean_arr = np.asarray(mean, dtype=np.float64)
    std_arr = np.maximum(
        np.asarray(standard_deviation, dtype=np.float64), np.finfo(np.float64).tiny
    )
    target_arr = np.asarray(target, dtype=np.float64)
    z = (target_arr - mean_arr) / std_arr
    return std_arr * (
        z * erf(z * _INV_SQRT_2) + _TWO_INV_SQRT_2PI * np.exp(-0.5 * z * z) - _INV_SQRT_PI
    )


def normal_quantile(probability: float) -> float:
    """Standard-normal inverse CDF via C-level Cephes ndtri."""
    if not 0.0 < probability < 1.0:
        raise ValueError("probability must be strictly between zero and one")
    return float(ndtri(probability))


__all__ = [
    "elbo_gaussian_crps",
    "elbo_gaussian_nll",
    "elbo_student_t_nll",
    "gaussian_crps",
    "gaussian_crps_numpy",
    "gaussian_kl_divergence",
    "gaussian_log_prob",
    "gaussian_nll",
    "hybrid_gaussian_elbo_nll",
    "inverse_softplus",
    "lognormal_aleatoric_moments",
    "normal_quantile",
    "npn_moments",
    "npn_moments_and_offdiag_utri",
    "npn_moments_diagnostic",
    "npn_offdiag_covariance",
    "predictive_gaussian_nll",
    "predictive_nll_crps_hybrid",
    "predictive_qlike_penalty",
    "predictive_student_t_nll_loss",
    "spiegelhalter_sigmoid_moment",
    "spiegelhalter_sigmoid_moments",
]
