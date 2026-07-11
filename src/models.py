import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Final, Tuple

from .constants import EB_LAMBDA_MIN, STD_FLOOR
from .probabilistic import EPS_PROB
from .student_t_math import _student_t_cdf_general, student_t_quantile

_EPS: Final = 1e-6
_LOG_SIGMA_MIN: Final = -10.0
_LOG_SIGMA_MAX: Final = 2.0
_LOG_SIGMA_RANGE: Final = _LOG_SIGMA_MAX - _LOG_SIGMA_MIN

_ACTIVATIONS = {
    "npn": lambda: NPNActivation(1.0, 2.0, 1.0),
}


def _raw_variance_to_log_var(raw_var):
    """Monotone bounded mapping to log variance, not log standard deviation."""
    return _LOG_SIGMA_MIN + _LOG_SIGMA_RANGE * torch.sigmoid(raw_var)


class NPNActivation(nn.Module):
    """NPN activation v(x) = r - q * exp(-tau * x^2 / 2)."""

    def __init__(self, r=1.0, q=2.0, tau=1.0):
        super().__init__()
        self.r = r
        self.q = q
        self.tau = tau

    def forward(self, x):
        return self.r - self.q * torch.exp(-self.tau * x.square() / 2.0)


@torch.jit.script
def npn_moments(
    mu: torch.Tensor, var: torch.Tensor,
    r: float = 1.0, q: float = 2.0, tau: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact marginal moments of ``v(X)`` for a Gaussian scalar ``X``.

    This identity is exact for each Gaussian marginal. In a network it is an
    assumed-density approximation because cross-unit covariance is discarded
    and each post-activation marginal is represented as Gaussian again.
    """
    log_q = math.log(q)
    tau_var = tau * var
    denom1 = 1.0 + tau_var
    denom2 = 2.0 * denom1 - 1.0
    # Once |mu| is this large the exponential contribution is exactly zero in
    # every supported floating dtype.  Clamping before squaring preserves that
    # representable result while avoiding overflow and 0*inf gradients.
    stable_mu = mu.clamp(-1.0e10, 1.0e10)
    tau_mu_sq = tau * stable_mu.square()

    log_eg = log_q - 0.5 * torch.log(denom1) - tau_mu_sq / (2.0 * denom1)
    e_gauss = torch.exp(log_eg)
    out_mean = r - e_gauss

    log_egsq = 2.0 * log_q - 0.5 * torch.log(denom2) - tau_mu_sq / denom2
    # E[g^2] - E[g]^2.  Factoring by E[g]^2 is accurate near zero variance,
    # but becomes 0 * inf for saturated activations.  Factoring by E[g^2]
    # instead is stable in both limits.  Compute the non-negative log ratio
    # algebraically, avoiding the indeterminate ``-inf - -inf`` as |mu| grows.
    log_ratio = (
        torch.log(denom1)
        - 0.5 * torch.log(denom2)
        + (tau_mu_sq / denom1) * (tau_var / denom2)
    ).clamp(min=0.0)
    out_var = torch.exp(log_egsq) * (-torch.expm1(-log_ratio))

    return out_mean, out_var


class VariationalLayer(nn.Module):
    def __init__(
        self, in_features, out_features, prior_std=0.1, rho_init=-2.0,
        std_floor: float = STD_FLOOR,
        # EB hyperprior parameters
        eb_a0: float = 1.0,
        eb_b0=None,
        eb_alpha: float = 0.1,
        eb_lambda_min: float = EB_LAMBDA_MIN,
    ):
        super().__init__()
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_rho = nn.Parameter(torch.empty(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_rho = nn.Parameter(torch.empty(out_features))

        prior_var_init = prior_std ** 2

        self.register_buffer(
            "prior_var",
            torch.tensor(prior_var_init, dtype=torch.float32),
        )
        self.register_buffer(
            "prior_log_var",
            torch.tensor(2.0 * math.log(prior_std), dtype=torch.float32),
        )
        self.register_buffer(
            "_inv_prior_var", torch.exp(-self.prior_log_var), persistent=False,
        )

        def _sync_inv_prior_var(*_):
            self._inv_prior_var.fill_(torch.exp(-self.prior_log_var).item())
        self.register_load_state_dict_post_hook(_sync_inv_prior_var)

        # EB hyperprior: mode of IG(a0,b0) = b0/(a0+1).
        self._eb_a0 = eb_a0
        self._eb_b0 = eb_b0 if eb_b0 is not None else prior_var_init * (eb_a0 + 1.0)
        self._eb_alpha = eb_alpha
        self._eb_lambda_min = eb_lambda_min

        self.rho_init = rho_init
        self.std_floor = float(std_floor)
        # Cached dummy KL returned by forward; registered so it follows .to(device/dtype).
        self.register_buffer("_zero_kl", torch.tensor(0.0, dtype=torch.float32), persistent=False)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight_mu)
        nn.init.normal_(self.bias_mu, 0.0, 0.05)
        nn.init.constant_(self.weight_rho, self.rho_init)
        nn.init.constant_(self.bias_rho, self.rho_init)

    def eb_update(self, beta: float) -> float:
        """Closed-form type-II MAP (empirical-Bayes) update of per-layer prior variance.

        Computes the posterior second-moment sum S_l, then applies a single
        damped update to λ_l = prior_var.  Called once per epoch (after burn-in)
        by the trainer — NOT by SGD.

        Returns new λ_l (float) for caller logging.
        """
        with torch.no_grad():
            w_var, b_var = self._compute_var()
            S_l = float(
                (self.weight_mu.square() + w_var).sum()
                + (self.bias_mu.square() + b_var).sum()
            )
            n_l = float(self.weight_mu.numel() + self.bias_mu.numel())

            half_beta = 0.5 * beta
            lambda_hat = (self._eb_b0 + half_beta * S_l) / (
                self._eb_a0 + half_beta * n_l + 1.0
            )
            lambda_hat = max(lambda_hat, self._eb_lambda_min)

            lam_old = float(self.prior_var)
            lam_new = (1.0 - self._eb_alpha) * lam_old + self._eb_alpha * lambda_hat
            lam_new = max(lam_new, self._eb_lambda_min)

            self.prior_var.fill_(lam_new)
            self.prior_log_var.fill_(math.log(lam_new))
            self._inv_prior_var.fill_(1.0 / lam_new)

            return lam_new

    def _compute_var(self):
        """Compute posterior variance from rho and refresh KL caches.

        Cached tensors are not moved by .to(device); call _compute_var() after
        moving the model. Live caches are consumed and nulled by kl_divergence().
        """
        w_std = self.std_floor + F.softplus(self.weight_rho)
        b_std = self.std_floor + F.softplus(self.bias_rho)
        w_var = w_std.square()
        b_var = b_std.square()
        object.__setattr__(self, "_cached_w_std", w_std.detach())
        object.__setattr__(self, "_cached_b_std", b_std.detach())
        object.__setattr__(self, "_cached_w_var", w_var.detach())
        object.__setattr__(self, "_cached_b_var", b_var.detach())
        if torch.is_grad_enabled():
            object.__setattr__(self, "_live_w_var", w_var)
            object.__setattr__(self, "_live_b_var", b_var)
        return w_var, b_var

    def kl_from_cached(self):
        """KL using cached var from last _compute_var() call (no recomputation)."""
        prior_log_var = self.prior_log_var
        inv_pv = self._inv_prior_var
        w_var = self._cached_w_var
        b_var = self._cached_b_var
        mu_sq_w = self.weight_mu.square()
        mu_sq_b = self.bias_mu.square()
        kl_w = 0.5 * (
            prior_log_var - torch.log(w_var)
            + (w_var + mu_sq_w) * inv_pv - 1.0
        )
        kl_b = 0.5 * (
            prior_log_var - torch.log(b_var)
            + (b_var + mu_sq_b) * inv_pv - 1.0
        )
        return kl_w.sum() + kl_b.sum()

    def kl_divergence(self):
        """Analytical KL(q||p), consuming any live variance cache."""
        live_w = getattr(self, "_live_w_var", None)
        live_b = getattr(self, "_live_b_var", None)
        if live_w is not None and live_b is not None:
            w_var, b_var = live_w, live_b
        else:
            w_var, b_var = self._compute_var()
        # Null after use to prevent stale cross-batch reuse.
        object.__setattr__(self, "_live_w_var", None)
        object.__setattr__(self, "_live_b_var", None)
        prior_log_var = self.prior_log_var
        inv_pv = self._inv_prior_var
        kl_w = 0.5 * (
            prior_log_var - torch.log(w_var)
            + (w_var + self.weight_mu.square()) * inv_pv - 1.0
        )
        kl_b = 0.5 * (
            prior_log_var - torch.log(b_var)
            + (b_var + self.bias_mu.square()) * inv_pv - 1.0
        )
        return kl_w.sum() + kl_b.sum()

    @staticmethod
    def _accum_grad(param, grad):
        if param.grad is None:
            param.grad = grad.reshape_as(param)
        else:
            param.grad.add_(grad.reshape_as(param))

    def add_kl_grads_single(self, scale):
        """Add analytical KL gradients scaled by scale (= beta/dataset_size).

        Reuses cached std/var from _compute_var(). Calls _compute_var() if caches are missing.
        """
        with torch.no_grad():
            # Ensure caches are populated
            if not hasattr(self, '_cached_w_std'):
                self._compute_var()
            inv_pv = self._inv_prior_var

            self._accum_grad(self.weight_mu, self.weight_mu * inv_pv * scale)
            self._accum_grad(self.bias_mu, self.bias_mu * inv_pv * scale)

            w_std = self._cached_w_std
            b_std = self._cached_b_std
            w_sig = torch.sigmoid(self.weight_rho)
            b_sig = torch.sigmoid(self.bias_rho)
            self._accum_grad(
                self.weight_rho,
                (inv_pv * w_std - w_std.reciprocal()) * w_sig * scale,
            )
            self._accum_grad(
                self.bias_rho,
                (inv_pv * b_std - b_std.reciprocal()) * b_sig * scale,
            )

    def forward(self, x):
        """Deterministic mean-weight forward. Returns (output, zero_kl)."""
        return F.linear(x, self.weight_mu, self.bias_mu), self._zero_kl

    def forward_probabilistic(self, input_mean, input_var):
        """Propagate diagonal Gaussian moments through a Bayesian linear layer.

        Marginal output moments are exact when input coordinates and the
        factorized Gaussian weights are mutually independent. Output
        covariance induced by shared inputs is intentionally not represented.
        """
        m = input_mean.to(torch.float32)
        v = input_var.to(torch.float32)

        out_mean = F.linear(m, self.weight_mu, self.bias_mu)

        w_var, b_var = self._compute_var()

        out_var = (
            F.linear(v, w_var + self.weight_mu.square(), b_var)
            + F.linear(m.square(), w_var)
        )
        return out_mean, out_var.clamp(min=0.0)

    def forward_probabilistic_deterministic(self, input_mean):
        """Exact linear moments for deterministic input.

        This is the ``input_var == 0`` specialization of
        :meth:`forward_probabilistic`; it avoids an all-zero tensor and one
        matrix multiplication in the first PFP layer.
        """
        m = input_mean.to(torch.float32)
        out_mean = F.linear(m, self.weight_mu, self.bias_mu)
        w_var, b_var = self._compute_var()
        out_var = F.linear(m.square(), w_var, b_var)
        return out_mean, out_var.clamp(min=0.0)


class BNN(nn.Module):
    def __init__(
        self,
        window_size=512,
        bnn_sizes=None,
        prior_std=0.5,
        likelihood="gaussian",
        num_features=5,
        dataset_size=1,
        activation="npn",
        rho_init=-3.0,
        horizon_steps=1.0,
        horizon_variance_steps=None,
        student_t_df=3.0,
        predict_mu=True,
    ):
        super().__init__()
        if likelihood == "mse":
            output_dim = 1
        elif likelihood == "gaussian":
            output_dim = 2
        else:
            raise ValueError(f"Unsupported likelihood: {likelihood}")
        if bnn_sizes is None:
            bnn_sizes = [512, 256, output_dim]
        elif bnn_sizes[-1] != output_dim:
            raise ValueError(f"Last layer must produce {output_dim} outputs")
        self.window_size = window_size
        self.num_features = num_features
        self.likelihood = likelihood
        self.dataset_size = float(dataset_size)
        self.horizon_steps = float(horizon_steps)
        if self.horizon_steps <= 0:
            raise ValueError("horizon_steps must be positive")
        self.horizon_variance_steps = float(
            horizon_steps if horizon_variance_steps is None
            else horizon_variance_steps
        )
        if self.horizon_variance_steps <= 0:
            raise ValueError("horizon_variance_steps must be positive")
        self.register_buffer(
            "_horizon_location_factor",
            torch.tensor(self.horizon_steps, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "_horizon_variance_factor",
            torch.tensor(self.horizon_variance_steps, dtype=torch.float32),
            persistent=False,
        )
        if not predict_mu:
            raise ValueError("Unified Student-t directional BNN requires predict_mu=True")
        self.predict_mu = True
        self.activation_name = "npn"
        self.activation = _ACTIVATIONS["npn"]()
        in_dim = window_size * num_features
        layers = []
        for out_dim in bnn_sizes:
            layers.append(VariationalLayer(in_dim, out_dim, prior_std, rho_init))
            in_dim = out_dim
        self.bnn_layers = nn.ModuleList(layers)
        # Uncertainty calibration scale (set by calibrate_uncertainty)
        self.register_buffer("uncertainty_scale", torch.tensor(1.0))
        if student_t_df <= 2.0001:
            raise ValueError("student_t_df must be greater than 2.0001")
        self.nu_raw = nn.Parameter(torch.tensor(
            math.log(math.expm1(student_t_df - 2.0001)), dtype=torch.float32,
        ))
        with torch.no_grad():
            for layer in self.bnn_layers[:-1]:
                layer.weight_mu.mul_(2.0)
            final_bias = self.bnn_layers[-1].bias_mu
            final_bias.zero_()
            if self.likelihood == "gaussian" and final_bias.numel() >= 2:
                # Initialize conditional variance near one normalized target
                # unit: per-step variance is 1/T.
                init_log_var = max(
                    _LOG_SIGMA_MIN,
                    min(_LOG_SIGMA_MAX, -math.log(self.horizon_variance_steps)),
                )
                probability = (init_log_var - _LOG_SIGMA_MIN) / _LOG_SIGMA_RANGE
                probability = max(1e-6, min(1.0 - 1e-6, probability))
                final_bias[1].fill_(math.log(probability / (1.0 - probability)))

    def forward(self, x_features):
        if x_features.shape[1:] != (self.window_size, self.num_features):
            raise ValueError(f"Expected shape (_, {self.window_size}, {self.num_features})")
        h = x_features.flatten(1)
        total_kl = 0.0
        for i, layer in enumerate(self.bnn_layers):
            h, kl = layer(h)
            total_kl = total_kl + kl
            if i < len(self.bnn_layers) - 1:
                h = self.activation(h)
        result = {"kl": total_kl}
        if self.likelihood == "gaussian":
            mean, raw_var = h.chunk(2, dim=-1)
            log_var = _raw_variance_to_log_var(raw_var)
            result.update({"mean": mean, "log_var": log_var})
        else:
            result["mean"] = h
        return result

    def student_t_df(self):
        """Learned degrees of freedom, smoothly constrained above two."""
        return 2.0001 + F.softplus(self.nu_raw)

    def _return_distribution(
        self, mean, mean_var, raw_var, *, include_probabilities=True
    ):
        """Moment-matched conditional Student-t return distribution.

        The heads are in normalized per-step log-return units. Conditional
        location scales with T and aleatoric standard deviation with sqrt(T).
        Gaussian epistemic location variance scales with T^2. Its convolution
        with Student-t noise is not Student-t; ``total_scale`` is the explicit
        moment-matched Student-t approximation.
        """
        df = self.student_t_df()
        location_factor = self._horizon_location_factor
        variance_factor = self._horizon_variance_factor
        location = mean * location_factor
        aleatoric_var = (
            torch.exp(_raw_variance_to_log_var(raw_var)) * variance_factor
        )
        epistemic_var = mean_var.clamp(min=0.0) * location_factor.square()
        total_var_raw = (aleatoric_var + epistemic_var).clamp_min(_EPS)
        calibration2 = self.uncertainty_scale.square()
        total_var = total_var_raw * calibration2
        total_scale = torch.sqrt(total_var * (df - 2.0) / df)
        result = {
            "mean": location,
            "location": location,
            "student_t_df": df,
            "student_t_scale": total_scale,
            "epistemic_var": epistemic_var,
            "aleatoric_var": aleatoric_var,
            "uncalibrated_total_var": total_var_raw,
            "total_var": total_var,
            "total_std": torch.sqrt(total_var),
        }
        if include_probabilities:
            standardized = location / total_scale.clamp_min(_EPS)
            raw_p_up = _student_t_cdf_general(standardized, df)
            p_up = EPS_PROB + (1.0 - 2.0 * EPS_PROB) * raw_p_up
            result["p_up"] = p_up
            result["p_down"] = 1.0 - p_up
        return result

    def predict_with_pfp(self, x_features, *, include_intervals=True):
        """Single-pass deterministic diagonal assumed-density propagation.

        Bayesian linear marginal moments and scalar NPN moments are exact under
        their local independence/Gaussian assumptions. Replacing joint hidden
        states by independent Gaussian marginals between layers is an ADF
        approximation; this method performs no stochastic sampling.
        """
        if self.activation_name != "npn":
            raise ValueError("PFP requires activation='npn'")
        if x_features.shape[1:] != (self.window_size, self.num_features):
            raise ValueError(f"Expected shape (_, {self.window_size}, {self.num_features})")

        was_training = self.training
        self.eval()
        with torch.no_grad():
            h_mean = x_features.flatten(1).to(torch.float32)
            act = self.activation

            for i, layer in enumerate(self.bnn_layers):
                if i == 0:
                    h_mean, h_var = layer.forward_probabilistic_deterministic(h_mean)
                else:
                    h_mean, h_var = layer.forward_probabilistic(h_mean, h_var)
                if i < len(self.bnn_layers) - 1:
                    h_mean, h_var = npn_moments(h_mean, h_var, act.r, act.q, act.tau)

            if self.likelihood == "gaussian":
                mean, raw_var_mean = h_mean.chunk(2, dim=-1)
                mean_var, _ = h_var.chunk(2, dim=-1)
                result = self._return_distribution(mean, mean_var, raw_var_mean)
            else:
                mean = h_mean
                mean_var = h_var
                zero = torch.zeros_like(mean)
                result = self._return_distribution(mean, mean_var, zero)
            if include_intervals:
                q95 = student_t_quantile(0.975, result["student_t_df"])
                q80 = student_t_quantile(0.9, result["student_t_df"])
                result["pred_interval_95"] = {
                    "lower": result["mean"] - q95 * result["student_t_scale"],
                    "upper": result["mean"] + q95 * result["student_t_scale"],
                }
                result["pred_interval_80"] = {
                    "lower": result["mean"] - q80 * result["student_t_scale"],
                    "upper": result["mean"] + q80 * result["student_t_scale"],
                }

        self.train(was_training)
        return result

    def forward_pfp_train(self, x_features):
        """Differentiable diagonal-ADF forward for training.

        No moment is detached: likelihood gradients therefore reach posterior
        variance parameters in every layer. ``log_var`` is the log of an
        approximate predictive variance (aleatoric plus epistemic), so the
        resulting Gaussian score is a moment-matched predictive objective, not
        the exact expected-log-likelihood term of a variational ELBO.
        """
        if self.activation_name != "npn":
            raise ValueError("PFP training requires activation='npn'")
        if x_features.shape[1:] != (self.window_size, self.num_features):
            raise ValueError(f"Expected shape (_, {self.window_size}, {self.num_features})")

        h_mean = x_features.flatten(1).to(torch.float32)
        act = self.activation

        for i, layer in enumerate(self.bnn_layers):
            if i == 0:
                h_mean, h_var = layer.forward_probabilistic_deterministic(h_mean)
            else:
                h_mean, h_var = layer.forward_probabilistic(h_mean, h_var)
            h_var = h_var.clamp(min=0.0)
            if i < len(self.bnn_layers) - 1:
                h_mean, h_var = npn_moments(h_mean, h_var, act.r, act.q, act.tau)
                h_var = h_var.clamp(min=0.0)

        result = {"kl": self.kl_divergence()}
        if self.likelihood == "gaussian":
            mean, raw_var = h_mean.chunk(2, dim=-1)
            mean_var, _ = h_var.chunk(2, dim=-1)
            # Student-t probabilities require an iterative incomplete-beta CDF.
            # The density objective needs only location, scale, and df, so avoid
            # constructing that unused graph during every training batch.
            distribution = self._return_distribution(
                mean, mean_var, raw_var, include_probabilities=False
            )
            distribution["log_var"] = distribution["total_var"].log()
            result.update(distribution)
        else:
            result["mean"] = h_mean

        return result

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, VariationalLayer):
                m.reset_parameters()

    def load_state_dict(self, state_dict, strict=True, assign=False):
        """Load legacy Gaussian checkpoints while adding learned Student-t df."""
        state_dict = dict(state_dict)
        state_dict.setdefault("nu_raw", self.nu_raw.detach().clone())
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def kl_divergence(self):
        return sum(layer.kl_divergence() for layer in self.bnn_layers)

    def add_kl_grads(self, scale):
        """Inject analytical KL-divergence gradients into all BNN layer parameters.

        Delegates to src.utils.kl.add_kl_grads. Returns total KL divergence
        (scalar tensor) for stats tracking.
        """
        from src.utils.kl import add_kl_grads as _add_kl_grads
        return _add_kl_grads(self.bnn_layers, scale)

    def posterior_width_diagnostics(self):
        """Return average posterior std across all layers for diagnostics."""
        avg_post_std = []
        for layer in self.bnn_layers:
            w_std = F.softplus(layer.weight_rho).mean().item()
            b_std = F.softplus(layer.bias_rho).mean().item()
            avg_post_std.append(w_std)
            avg_post_std.append(b_std)
        return sum(avg_post_std) / len(avg_post_std) if avg_post_std else 0.0
