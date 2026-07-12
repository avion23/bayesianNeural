import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .canonical_bnn import (
    EPS_VARIANCE as _EPS,
    LOG_VARIANCE_MAX as _LOG_SIGMA_MAX,
    LOG_VARIANCE_MIN as _LOG_SIGMA_MIN,
    LOG_VARIANCE_RANGE as _LOG_SIGMA_RANGE,
    NPNActivation, VariationalLayer, npn_moments,
    raw_variance_to_log_var as _raw_variance_to_log_var,
    student_t_direction_probability, student_t_moment_match,
)
from .student_t_math import _student_t_cdf_general, student_t_quantile

_ACTIVATIONS = {"npn": lambda: NPNActivation(1.0, 2.0, 1.0)}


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
        result = student_t_moment_match(
            mean, mean_var, raw_var, df, self._horizon_location_factor,
            self._horizon_variance_factor, self.uncertainty_scale,
        )
        if include_probabilities:
            p_up, p_down = student_t_direction_probability(
                result["location"], result["student_t_scale"], df
            )
            result["p_up"] = p_up
            result["p_down"] = p_down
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
            if i < len(self.bnn_layers) - 1:
                h_mean, h_var = npn_moments(h_mean, h_var, act.r, act.q, act.tau)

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
