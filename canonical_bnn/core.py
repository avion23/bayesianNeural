"""Canonical single-pass analytical PFP-BNN primitives.

This module is the deliberately small compatibility boundary shared with the
crypto-updown project.  Application models may choose different heads and
input adapters, but must use these moment, posterior, KL, and Student-t
operations unchanged.
"""
from __future__ import annotations

import math
from typing import Final, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .student_t_math import _student_t_cdf_general

EB_LAMBDA_MIN: Final = 1e-8
STD_FLOOR: Final = 1e-4
EPS_PROB: Final = 1e-7

CANONICAL_BNN_API_VERSION: Final = "1.0"
EPS_VARIANCE: Final = 1e-6
LOG_VARIANCE_MIN: Final = -10.0
LOG_VARIANCE_MAX: Final = 2.0
LOG_VARIANCE_RANGE: Final = LOG_VARIANCE_MAX - LOG_VARIANCE_MIN


def _sync_inv_prior_var_after_load(module, _incompatible_keys):
    """Refresh the non-persistent inverse-prior cache after state loading."""
    module._inv_prior_var.copy_(torch.exp(-module.prior_log_var))


def raw_variance_to_log_var(raw_var: torch.Tensor) -> torch.Tensor:
    """Map an unconstrained head to bounded log variance (not log std)."""
    return LOG_VARIANCE_MIN + LOG_VARIANCE_RANGE * torch.sigmoid(raw_var)


class NPNActivation(nn.Module):
    """NPN activation ``r - q exp(-tau*x^2/2)``."""

    def __init__(self, r=1.0, q=2.0, tau=1.0):
        super().__init__()
        self.r, self.q, self.tau = r, q, tau

    def forward(self, x):
        return self.r - self.q * torch.exp(-self.tau * x.square() / 2.0)


@torch.jit.script
def npn_moments(
    mu: torch.Tensor, var: torch.Tensor,
    r: float = 1.0, q: float = 2.0, tau: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact scalar Gaussian moments; diagonal network use is ADF."""
    tau_var = tau * var
    denom1 = 1.0 + tau_var
    denom2 = 2.0 * denom1 - 1.0
    stable_mu = mu.clamp(-1.0e10, 1.0e10)
    tau_mu_sq = tau * stable_mu.square()
    e_gauss = q * torch.rsqrt(denom1) * torch.exp(-tau_mu_sq / (2.0 * denom1))
    out_mean = r - e_gauss
    log_egsq = 2.0 * math.log(q) - 0.5 * torch.log(denom2) - tau_mu_sq / denom2
    log_ratio = (
        torch.log(denom1) - 0.5 * torch.log(denom2)
        + (tau_mu_sq / denom1) * (tau_var / denom2)
    ).clamp(min=0.0)
    return out_mean, torch.exp(log_egsq) * (-torch.expm1(-log_ratio))


class VariationalLayer(nn.Module):
    """Factorized Gaussian Bayesian linear layer with analytical moments/KL."""

    def __init__(self, in_features, out_features, prior_std=0.1, rho_init=-2.0,
                 std_floor: float = STD_FLOOR, eb_a0: float = 1.0,
                 eb_b0=None, eb_alpha: float = 0.1,
                 eb_lambda_min: float = EB_LAMBDA_MIN):
        super().__init__()
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_rho = nn.Parameter(torch.empty(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_rho = nn.Parameter(torch.empty(out_features))
        prior_var_init = prior_std ** 2
        self.register_buffer("prior_var", torch.tensor(prior_var_init, dtype=torch.float32))
        self.register_buffer("prior_log_var", torch.tensor(2.0 * math.log(prior_std), dtype=torch.float32))
        self.register_buffer("_inv_prior_var", torch.exp(-self.prior_log_var), persistent=False)

        self.register_load_state_dict_post_hook(_sync_inv_prior_var_after_load)
        self._eb_a0 = eb_a0
        self._eb_b0 = eb_b0 if eb_b0 is not None else prior_var_init * (eb_a0 + 1.0)
        self._eb_alpha = eb_alpha
        self._eb_lambda_min = eb_lambda_min
        self.rho_init = rho_init
        self.std_floor = float(std_floor)
        self.register_buffer("_zero_kl", torch.tensor(0.0), persistent=False)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight_mu)
        nn.init.normal_(self.bias_mu, 0.0, 0.05)
        nn.init.constant_(self.weight_rho, self.rho_init)
        nn.init.constant_(self.bias_rho, self.rho_init)

    def _compute_var(self):
        w_std = self.std_floor + F.softplus(self.weight_rho)
        b_std = self.std_floor + F.softplus(self.bias_rho)
        w_var, b_var = w_std.square(), b_std.square()
        for name, value in (("_cached_w_std", w_std.detach()), ("_cached_b_std", b_std.detach()),
                            ("_cached_w_var", w_var.detach()), ("_cached_b_var", b_var.detach())):
            object.__setattr__(self, name, value)
        if torch.is_grad_enabled():
            object.__setattr__(self, "_live_w_var", w_var)
            object.__setattr__(self, "_live_b_var", b_var)
        return w_var, b_var

    def eb_update(self, beta: float) -> float:
        with torch.no_grad():
            w_var, b_var = self._compute_var()
            second_moment = float((self.weight_mu.square() + w_var).sum()
                                  + (self.bias_mu.square() + b_var).sum())
            count = float(self.weight_mu.numel() + self.bias_mu.numel())
            half_beta = 0.5 * beta
            estimate = max((self._eb_b0 + half_beta * second_moment)
                           / (self._eb_a0 + half_beta * count + 1.0), self._eb_lambda_min)
            updated = max((1.0 - self._eb_alpha) * float(self.prior_var)
                          + self._eb_alpha * estimate, self._eb_lambda_min)
            self.prior_var.fill_(updated)
            self.prior_log_var.fill_(math.log(updated))
            self._inv_prior_var.fill_(1.0 / updated)
            return updated

    def _kl(self, w_var, b_var):
        kl_w = 0.5 * (self.prior_log_var - torch.log(w_var)
                      + (w_var + self.weight_mu.square()) * self._inv_prior_var - 1.0)
        kl_b = 0.5 * (self.prior_log_var - torch.log(b_var)
                      + (b_var + self.bias_mu.square()) * self._inv_prior_var - 1.0)
        return kl_w.sum() + kl_b.sum()

    def kl_from_cached(self):
        return self._kl(self._cached_w_var, self._cached_b_var)

    def kl_divergence(self):
        w_var, b_var = getattr(self, "_live_w_var", None), getattr(self, "_live_b_var", None)
        if w_var is None or b_var is None:
            w_var, b_var = self._compute_var()
        object.__setattr__(self, "_live_w_var", None)
        object.__setattr__(self, "_live_b_var", None)
        return self._kl(w_var, b_var)

    @staticmethod
    def _accum_grad(parameter, gradient):
        if parameter.grad is None:
            parameter.grad = gradient.reshape_as(parameter)
        else:
            parameter.grad.add_(gradient.reshape_as(parameter))

    def add_kl_grads_single(self, scale):
        with torch.no_grad():
            if not hasattr(self, "_cached_w_std"):
                self._compute_var()
            for mu in (self.weight_mu, self.bias_mu):
                self._accum_grad(mu, mu * self._inv_prior_var * scale)
            for rho, std in ((self.weight_rho, self._cached_w_std),
                             (self.bias_rho, self._cached_b_std)):
                gradient = (self._inv_prior_var * std - std.reciprocal()) * torch.sigmoid(rho) * scale
                self._accum_grad(rho, gradient)

    def forward(self, x, sample=False, return_kl_grad=True):
        """Mean-weight compatibility forward; PFP never samples."""
        del sample, return_kl_grad
        x = x.to(device=self.weight_mu.device, dtype=torch.float32)
        return F.linear(x, self.weight_mu, self.bias_mu), self._zero_kl

    def forward_probabilistic(self, input_mean, input_var):
        mean = input_mean.to(device=self.weight_mu.device, dtype=torch.float32)
        var = input_var.to(device=self.weight_mu.device, dtype=torch.float32)
        out_mean = F.linear(mean, self.weight_mu, self.bias_mu)
        w_var, b_var = self._compute_var()
        out_var = F.linear(var, w_var + self.weight_mu.square(), b_var) + F.linear(mean.square(), w_var)
        return out_mean, out_var.clamp(min=0.0)

    def forward_probabilistic_deterministic(self, input_mean):
        mean = input_mean.to(device=self.weight_mu.device, dtype=torch.float32)
        w_var, b_var = self._compute_var()
        return (F.linear(mean, self.weight_mu, self.bias_mu),
                F.linear(mean.square(), w_var, b_var).clamp(min=0.0))


def student_t_moment_match(mean, mean_var, raw_var, df, location_factor,
                           variance_factor, uncertainty_scale):
    """Moment-match Gaussian epistemic plus Student-t aleatoric uncertainty."""
    location = mean * location_factor
    aleatoric_var = torch.exp(raw_variance_to_log_var(raw_var)) * variance_factor
    epistemic_var = mean_var.clamp(min=0.0) * location_factor.square()
    uncalibrated_total_var = (aleatoric_var + epistemic_var).clamp_min(EPS_VARIANCE)
    total_var = uncalibrated_total_var * uncertainty_scale.square()
    return {
        "mean": location, "location": location, "student_t_df": df,
        "student_t_scale": torch.sqrt(total_var * (df - 2.0) / df),
        "epistemic_var": epistemic_var, "aleatoric_var": aleatoric_var,
        "uncalibrated_total_var": uncalibrated_total_var,
        "total_var": total_var, "total_std": torch.sqrt(total_var),
    }


def student_t_direction_probability(location, scale, df):
    """Return P(return > 0) from a Student-t location/scale distribution."""
    standardized = location / scale.clamp_min(EPS_VARIANCE)
    raw_p_up = _student_t_cdf_general(standardized, df)
    p_up = EPS_PROB + (1.0 - 2.0 * EPS_PROB) * raw_p_up
    return p_up, 1.0 - p_up
