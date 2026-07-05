import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Final, Optional, Tuple

from .constants import EPS_LOG, EPS_TIGHT, EPS_PROB, EB_LAMBDA_MIN, STD_FLOOR

_EPS: Final = 1e-6
_VAR_FLOOR: Final = 1e-4
_LOG_SIGMA_MIN: Final = -10.0
_LOG_SIGMA_MAX: Final = 2.0
_LOG_SIGMA_RANGE: Final = _LOG_SIGMA_MAX - _LOG_SIGMA_MIN

_ACTIVATIONS = {
    "leaky_relu": lambda: nn.LeakyReLU(0.01),
    "gelu": nn.GELU,
    "silu": nn.SiLU,
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "npn": lambda: NPNActivation(1.0, 2.0, 1.0),
}


def _raw_variance_to_log_var(raw_var):
    """Monotone bounded mapping: log_sigma = MIN + RANGE * sigmoid(h)."""
    return _LOG_SIGMA_MIN + _LOG_SIGMA_RANGE * torch.sigmoid(raw_var)


def _inverse_softplus(value: float) -> float:
    return math.log(math.expm1(value))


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
    """Exact E[v(X)] and Var[v(X)] for X ~ N(mu, var), v = NPNActivation.

    JIT-compiled for kernel fusion on both Mac (BLAS) and ARM (NEON).
    """
    log_q = math.log(q)
    tau_var = tau * var
    denom1 = 1.0 + tau_var
    denom2 = 2.0 * denom1 - 1.0
    tau_mu_sq = tau * mu.square()

    log_eg = log_q - 0.5 * torch.log(denom1) - tau_mu_sq / (2.0 * denom1)
    e_gauss = torch.exp(log_eg)
    out_mean = r - e_gauss

    log_egsq = 2.0 * log_q - 0.5 * torch.log(denom2) - tau_mu_sq / denom2
    e_gauss_sq = torch.exp(log_egsq)
    out_var = (e_gauss_sq - e_gauss.square()).clamp(min=0.0)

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

        # EB hyperprior: mode of IG(a0,b0) = b0/(a0+1).
        self._eb_a0 = eb_a0
        self._eb_b0 = eb_b0 if eb_b0 is not None else prior_var_init * (eb_a0 + 1.0)
        self._eb_alpha = eb_alpha
        self._eb_lambda_min = eb_lambda_min
        self._prior_var_min = prior_var_init * 0.5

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
        object.__setattr__(self, "_inv_prior_var", torch.exp(-self.prior_log_var).detach())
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

    def alpha_divergence(self, alpha=0.0):
        """Compute alpha-divergence D_alpha(q || p) for diagonal Gaussians.

        When alpha=0, this reduces to KL(q || p) (the current default).
        When alpha=0.5, this is Hellinger distance (up to constant).
        When alpha=-1, this is reverse KL (mass-covering).
        """
        if abs(alpha) < 1e-6:
            return self.kl_divergence()

        w_var, b_var = self._compute_var()
        mu_sq_w = self.weight_mu.square()
        mu_sq_b = self.bias_mu.square()
        prior_var = self.prior_var

        coeff = 1.0 / (alpha * (alpha - 1.0))

        ratio_w = w_var / prior_var
        log_ratio_w = torch.log(ratio_w.clamp(min=1e-12))
        exp_w = torch.exp(alpha * (alpha - 1.0) * mu_sq_w / (2.0 * prior_var))
        div_w = coeff * (
            torch.exp(alpha * log_ratio_w + (1.0 - alpha) * 0.5 * log_ratio_w) * exp_w
            - 1.0
        )

        ratio_b = b_var / prior_var
        log_ratio_b = torch.log(ratio_b.clamp(min=1e-12))
        exp_b = torch.exp(alpha * (alpha - 1.0) * mu_sq_b / (2.0 * prior_var))
        div_b = coeff * (
            torch.exp(alpha * log_ratio_b + (1.0 - alpha) * 0.5 * log_ratio_b) * exp_b
            - 1.0
        )

        return div_w.sum() + div_b.sum()

    def add_alpha_grads_single(self, alpha, scale):
        """Add analytical alpha-divergence gradients scaled by scale.

        Falls back to KL gradients when alpha is near 0 or 1.
        """
        if abs(alpha) < 1e-6 or abs(alpha - 1.0) < 1e-6:
            return self.add_kl_grads_single(scale)

        with torch.no_grad():
            inv_pv = self._inv_prior_var
            w_var, b_var = self._compute_var()
            mu_sq_w = self.weight_mu.square()
            mu_sq_b = self.bias_mu.square()
            prior_var = self.prior_var

            w_std = self._cached_w_std
            b_std = self._cached_b_std
            w_sig = torch.sigmoid(self.weight_rho)
            b_sig = torch.sigmoid(self.bias_rho)

            coeff = 1.0 / (alpha * (alpha - 1.0))

            ratio_w = w_var / prior_var
            log_ratio_w = torch.log(ratio_w.clamp(min=1e-12))
            exp_w = torch.exp(alpha * (alpha - 1.0) * mu_sq_w / (2.0 * prior_var))
            base_w = coeff * torch.exp(
                alpha * log_ratio_w + (1.0 - alpha) * 0.5 * log_ratio_w
            )

            grad_mu_w = base_w * exp_w * alpha * (alpha - 1.0) * self.weight_mu / prior_var
            grad_rho_w = base_w * exp_w * (
                alpha * w_var / prior_var - (1.0 - alpha) / (2.0 * w_var.clamp(min=1e-12))
            ) * 2.0 * w_std * w_sig

            ratio_b = b_var / prior_var
            log_ratio_b = torch.log(ratio_b.clamp(min=1e-12))
            exp_b = torch.exp(alpha * (alpha - 1.0) * mu_sq_b / (2.0 * prior_var))
            base_b = coeff * torch.exp(
                alpha * log_ratio_b + (1.0 - alpha) * 0.5 * log_ratio_b
            )

            grad_mu_b = base_b * exp_b * alpha * (alpha - 1.0) * self.bias_mu / prior_var
            grad_rho_b = base_b * exp_b * (
                alpha * b_var / prior_var - (1.0 - alpha) / (2.0 * b_var.clamp(min=1e-12))
            ) * 2.0 * b_std * b_sig

            self._accum_grad(self.weight_mu, grad_mu_w * scale)
            self._accum_grad(self.bias_mu, grad_mu_b * scale)
            self._accum_grad(self.weight_rho, grad_rho_w * scale)
            self._accum_grad(self.bias_rho, grad_rho_b * scale)

    def forward(self, x):
        """Deterministic mean-weight forward. Returns (output, zero_kl)."""
        return F.linear(x, self.weight_mu, self.bias_mu), self._zero_kl

    def forward_probabilistic(self, input_mean, input_var):
        """Propagate independent Gaussian mean/variance through the linear layer."""
        m = input_mean.to(torch.float32)
        v = input_var.to(torch.float32)

        out_mean = F.linear(m, self.weight_mu, self.bias_mu)

        w_var, b_var = self._compute_var()

        out_var = (
            F.linear(v, w_var + self.weight_mu.square(), b_var)
            + F.linear(m.square(), w_var)
        )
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
        activation="leaky_relu",
        rho_init=-3.0,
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
        self.activation_name = activation
        if activation not in _ACTIVATIONS:
            raise ValueError(
                f"activation must be one of {list(_ACTIVATIONS)}, got '{activation}'"
            )
        self.activation = _ACTIVATIONS[activation]()
        in_dim = window_size * num_features
        layers = []
        for out_dim in bnn_sizes:
            layers.append(VariationalLayer(in_dim, out_dim, prior_std, rho_init))
            in_dim = out_dim
        self.bnn_layers = nn.ModuleList(layers)
        # Uncertainty calibration scale (set by calibrate_uncertainty)
        self.register_buffer("uncertainty_scale", torch.tensor(1.0))
        if activation == "npn":
            with torch.no_grad():
                for layer in self.bnn_layers[:-1]:
                    layer.weight_mu.mul_(2.0)
                final_bias = self.bnn_layers[-1].bias_mu
                final_bias.zero_()
                if self.likelihood == "gaussian" and final_bias.numel() >= 2:
                    final_bias[1].fill_(math.log(5.0))  # sigmoid(log(5)) = 5/6 → log_var = -10 + 12*(5/6) = 0 → σ² = 1.0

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

    def predict_with_pfp(self, x_features):
        """Single-pass analytical epistemic uncertainty for NPN models."""
        if self.activation_name != "npn":
            raise ValueError("PFP requires activation='npn'")
        if x_features.shape[1:] != (self.window_size, self.num_features):
            raise ValueError(f"Expected shape (_, {self.window_size}, {self.num_features})")

        was_training = self.training
        self.eval()
        with torch.no_grad():
            h_mean = x_features.flatten(1).to(torch.float32)
            h_var = torch.zeros_like(h_mean)
            act = self.activation

            for i, layer in enumerate(self.bnn_layers):
                h_mean, h_var = layer.forward_probabilistic(h_mean, h_var)
                if i < len(self.bnn_layers) - 1:
                    h_mean, h_var = npn_moments(h_mean, h_var, act.r, act.q, act.tau)

            if self.likelihood == "gaussian":
                mean, raw_var_mean = h_mean.chunk(2, dim=-1)
                mean_var, _ = h_var.chunk(2, dim=-1)
                aleatoric_var = torch.exp(_raw_variance_to_log_var(raw_var_mean))
            else:
                mean = h_mean
                mean_var = h_var
                aleatoric_var = torch.zeros_like(mean)

            total_var = mean_var.clamp(min=0.0) + aleatoric_var.clamp(min=0.0)
            total_std = torch.sqrt(total_var + _EPS)
            result = {
                "mean": mean,
                "epistemic_var": mean_var.clamp(min=0.0),
                "aleatoric_var": aleatoric_var.clamp(min=0.0),
                "total_var": total_var,
                "total_std": total_std * self.uncertainty_scale,
            }
            result["pred_interval_95"] = {
                "lower": mean - 1.96 * result["total_std"],
                "upper": mean + 1.96 * result["total_std"],
            }
            result["pred_interval_80"] = {
                "lower": mean - 1.28 * result["total_std"],
                "upper": mean + 1.28 * result["total_std"],
            }

        self.train(was_training)
        return result

    def forward_pfp_train(self, x_features):
        """Differentiable PFP forward for training with npn activation.

        Propagates (mean, var) through layers, detaching variance at NPN
        moments and before output transformation. Returns dict with mean,
        log_var, and kl for use with compute_loss.
        """
        if self.activation_name != "npn":
            raise ValueError("PFP training requires activation='npn'")
        if x_features.shape[1:] != (self.window_size, self.num_features):
            raise ValueError(f"Expected shape (_, {self.window_size}, {self.num_features})")

        h_mean = x_features.flatten(1).to(torch.float32)
        h_var = torch.zeros_like(h_mean)
        act = self.activation

        for i, layer in enumerate(self.bnn_layers):
            h_mean, h_var = layer.forward_probabilistic(h_mean, h_var)
            h_var = h_var.clamp(min=0.0)
            if i < len(self.bnn_layers) - 1:
                h_mean, h_var = npn_moments(h_mean, h_var.detach(), act.r, act.q, act.tau)
                h_var = h_var.clamp(min=0.0)

        result = {"kl": self.kl_divergence()}
        if self.likelihood == "gaussian":
            mean, raw_var = h_mean.chunk(2, dim=-1)
            mean_var, _ = h_var.chunk(2, dim=-1)
            aleatoric_log_var = _raw_variance_to_log_var(raw_var)
            # Total variance = aleatoric + epistemic, both differentiable.
            # The NLL loss trains the model to properly partition uncertainty.
            aleatoric_var = torch.exp(aleatoric_log_var)
            total_var = aleatoric_var + mean_var.clamp(min=0.0)
            log_var = torch.log(total_var + 1e-8)
            result.update({"mean": mean, "log_var": log_var, "epistemic_var": mean_var})
        else:
            result["mean"] = h_mean

        return result

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, VariationalLayer):
                m.reset_parameters()

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def kl_divergence(self):
        return sum(layer.kl_divergence() for layer in self.bnn_layers)

    def alpha_divergence(self, alpha=0.0):
        """Compute alpha-divergence D_alpha(q || p). alpha=0 reduces to KL."""
        if abs(alpha) < 1e-6 or abs(alpha - 1.0) < 1e-6:
            return self.kl_divergence()
        return sum(
            layer.alpha_divergence(alpha) for layer in self.bnn_layers
        )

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


class MultiBranchBNN(nn.Module):
    def __init__(self, branch_configs=None, fusion_sizes=None, head_sizes=None, prior_std=0.3, likelihood="gaussian", dataset_size=1):
        super().__init__()
        output_dim = 2 if likelihood == "gaussian" else 1
        if branch_configs is None:
            branch_configs = {
                "1m": {"input_size": 134 * 6, "sizes": [512, 256, 128]},
                "15m": {"input_size": 9 * 6, "sizes": [256, 128, 64]},
                "1h": {"input_size": 3 * 6, "sizes": [128, 64, 32]},
            }
        if fusion_sizes is None:
            fusion_sizes = [256, 128]
        if head_sizes is None:
            head_sizes = [64, output_dim]
        elif head_sizes[-1] != output_dim:
            raise ValueError("Head output dimension mismatch")
        self.likelihood = likelihood
        self.dataset_size = float(dataset_size)
        self.encoders = nn.ModuleDict()
        for name, cfg in branch_configs.items():
            layers = []
            in_size = cfg["input_size"]
            for out_size in cfg["sizes"]:
                layers.append(VariationalLayer(in_size, out_size, prior_std))
                in_size = out_size
            self.encoders[name] = nn.ModuleList(layers)
        fusion_input = sum(cfg["sizes"][-1] for cfg in branch_configs.values())
        fusion_dims = [fusion_input] + fusion_sizes
        self.fusion_layers = nn.ModuleList([VariationalLayer(i, o, prior_std) for i, o in zip(fusion_dims[:-1], fusion_dims[1:])])
        head_dims = [fusion_sizes[-1]] + head_sizes
        self.head_layers = nn.ModuleList([VariationalLayer(i, o, prior_std) for i, o in zip(head_dims[:-1], head_dims[1:])])
        self.register_buffer("uncertainty_scale", torch.tensor(1.0))

    def _process_branch(self, x, layers):
        h = x.flatten(1)
        kl = 0.0
        for i, layer in enumerate(layers):
            h, layer_kl = layer(h)
            kl = kl + layer_kl
            if i < len(layers) - 1:
                h = F.leaky_relu(h, 0.01)
        return h, kl

    def forward(self, x_1m, x_15m, x_1h):
        inputs = {"1m": x_1m, "15m": x_15m, "1h": x_1h}
        total_kl = 0.0
        branch_outputs = []
        for name, layers in self.encoders.items():
            h, kl = self._process_branch(inputs[name], layers)
            branch_outputs.append(h)
            total_kl = total_kl + kl
        h = torch.cat(branch_outputs, dim=1)
        for i, layer in enumerate(self.fusion_layers):
            h, kl = layer(h)
            total_kl = total_kl + kl
            if i < len(self.fusion_layers) - 1:
                h = F.leaky_relu(h, 0.01)
        for i, layer in enumerate(self.head_layers):
            h, kl = layer(h)
            total_kl = total_kl + kl
            if i < len(self.head_layers) - 1:
                h = F.leaky_relu(h, 0.01)
        result = {"kl": total_kl}
        if self.likelihood == "gaussian":
            mean, raw_var = h.chunk(2, dim=-1)
            log_var = _raw_variance_to_log_var(raw_var)
            result.update({"mean": mean, "log_var": log_var})
        else:
            result["mean"] = h
        return result

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, VariationalLayer):
                m.reset_parameters()

    def add_kl_grads(self, scale):
        """Inject analytical KL-divergence gradients into all layers.

        Delegates to src.utils.kl.add_kl_grads. Returns total KL divergence
        (scalar tensor) for stats tracking.
        """
        from src.utils.kl import add_kl_grads as _add_kl_grads
        all_layers = []
        for layers in self.encoders.values():
            all_layers.extend(layers)
        all_layers.extend(self.fusion_layers)
        all_layers.extend(self.head_layers)
        return _add_kl_grads(nn.ModuleList(all_layers), scale)

    def alpha_divergence(self, alpha=0.0):
        """Compute alpha-divergence D_alpha(q || p). alpha=0 reduces to KL."""
        if abs(alpha) < 1e-6:
            return sum(l.kl_divergence() for l in self.bnn_layers)
        return sum(
            l.alpha_divergence(alpha) for l in self.bnn_layers
        )

    def posterior_width_diagnostics(self):
        """Return average posterior std across all layers."""
        all_layers = []
        for layers in self.encoders.values():
            all_layers.extend(layers)
        all_layers.extend(self.fusion_layers)
        all_layers.extend(self.head_layers)
        avg_post_std = []
        for layer in all_layers:
            w_std = F.softplus(layer.weight_rho).mean().item()
            b_std = F.softplus(layer.bias_rho).mean().item()
            avg_post_std.append(w_std)
            avg_post_std.append(b_std)
        return sum(avg_post_std) / len(avg_post_std) if avg_post_std else 0.0
