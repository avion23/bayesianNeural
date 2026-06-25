import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Final, Optional

from .constants import EPS_LOG, EPS_TIGHT, EPS_PROB

_EPS: Final = 1e-6


class NPNActivation(nn.Module):
    """NPN activation v(x) = r - q * exp(-tau * x^2 / 2)."""

    def __init__(self, r=1.0, q=2.0, tau=1.0):
        super().__init__()
        self.r = r
        self.q = q
        self.tau = tau

    def forward(self, x):
        return self.r - self.q * torch.exp(-self.tau * x.square() / 2.0)


def npn_moments(mu, var, r=1.0, q=2.0, tau=1.0):
    """Exact E[v(X)] and Var[v(X)] for X ~ N(mu, var), v = NPNActivation."""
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
    _DEFAULT_NOISE_BUF_ROWS = 1024

    def __init__(self, in_features, out_features, prior_std=1.0, rho_init=-3.0):
        super().__init__()
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_rho = nn.Parameter(torch.empty(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_rho = nn.Parameter(torch.empty(out_features))
        self.register_buffer(
            "prior_log_var",
            torch.tensor(2.0 * math.log(prior_std), dtype=torch.float32),
        )
        self.rho_init = rho_init
        self._tiny = torch.finfo(torch.float32).tiny
        # Pre-allocated noise buffer to avoid allocation per forward pass
        self.register_buffer(
            "_noise_buf",
            torch.empty(self._DEFAULT_NOISE_BUF_ROWS, out_features),
            persistent=False,
        )
        # When True, forward() slices _noise_buf without regenerating. Set by
        # prefill_noise() so one normal_() per epoch replaces one per batch.
        # Must be reset via reset_noise_prefill() before MC sampling so each
        # draw gets fresh noise.
        self._noise_prefilled = False
        # Cached dummy KL returned by forward; registered so it follows .to(device/dtype)
        self.register_buffer(
            "_zero_kl", torch.tensor(0.0, dtype=torch.float32), persistent=False
        )
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight_mu)
        nn.init.normal_(self.bias_mu, 0.0, 0.05)
        nn.init.constant_(self.weight_rho, self.rho_init)
        nn.init.constant_(self.bias_rho, self.rho_init)

    def _compute_var(self):
        """Compute posterior variance from rho (softplus + square).

        Caches std/var for reuse in _add_kl_grads. Uses object.__setattr__
        for the non-Parameter cache tensors to bypass nn.Module.__setattr__
        isinstance checks.
        """
        w_std = F.softplus(self.weight_rho) + self._tiny
        b_std = F.softplus(self.bias_rho) + self._tiny
        w_var = w_std.square()
        b_var = b_std.square()
        object.__setattr__(self, "_cached_w_std", w_std.detach())
        object.__setattr__(self, "_cached_b_std", b_std.detach())
        object.__setattr__(self, "_cached_w_var", w_var.detach())
        object.__setattr__(self, "_cached_b_var", b_var.detach())
        return w_var, b_var

    def kl_divergence(self):
        """Analytical KL(q||p). Standalone version for eval/external callers."""
        w_var, b_var = self._compute_var()
        prior_log_var = self.prior_log_var
        inv_pv = torch.exp(-prior_log_var)

        kl_w = 0.5 * (
            prior_log_var - torch.log(w_var)
            + (w_var + self.weight_mu.square()) * inv_pv
            - 1.0
        )
        kl_b = 0.5 * (
            prior_log_var - torch.log(b_var)
            + (b_var + self.bias_mu.square()) * inv_pv
            - 1.0
        )
        return kl_w.sum() + kl_b.sum()

    @staticmethod
    def _accum_grad(param, grad):
        if param.grad is None:
            param.grad = grad.reshape_as(param)
        else:
            param.grad.add_(grad)

    def _add_kl_grads(self, scale):
        """Add analytical KL gradients scaled by scale (= beta/dataset_size).

        Reuses cached std/var from _compute_var().
        """
        with torch.no_grad():
            inv_pv = torch.exp(-self.prior_log_var)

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

    def prefill_noise(self, max_batch_size):
        """Pre-generate Gaussian noise for the whole epoch in one call.

        Fills ``_noise_buf`` once so :meth:`forward` can slice without calling
        ``normal_()`` per batch. Within an epoch every batch reuses the same
        ``[0:bs]`` slice; this is acceptable because weight updates between
        batches change ``mean`` and ``activation_std``, so the output and its
        gradient still differ across batches. KL does not depend on noise.

        Must be reset via :meth:`reset_noise_prefill` (or never used) when
        fresh per-call noise is required (e.g. MC sampling).
        """
        out_features = self.weight_mu.shape[0]
        if (
            self._noise_buf.size(0) < max_batch_size
            or self._noise_buf.size(1) != out_features
        ):
            self._noise_buf = torch.empty(
                max_batch_size, out_features, device=self.weight_mu.device
            )
        self._noise_buf[:max_batch_size].normal_()
        self._noise_prefilled = True

    def reset_noise_prefill(self):
        """Restore per-forward noise regeneration (disables prefill mode)."""
        self._noise_prefilled = False

    def forward(self, x, sample=True):
        if not sample:
            return F.linear(x, self.weight_mu, self.bias_mu), self._zero_kl

        with torch.autocast(device_type=x.device.type, enabled=False):
            w_var, b_var = self._compute_var()
            mean = F.linear(x, self.weight_mu, self.bias_mu)
            activation_var = F.linear(x.square(), w_var, b_var)
            activation_std = torch.sqrt(activation_var + self._tiny)
            # Reuse pre-allocated noise buffer when possible
            bs = mean.size(0)
            if self._noise_prefilled and bs <= self._noise_buf.size(0):
                noise = self._noise_buf[:bs]
            elif bs <= self._noise_buf.size(0):
                noise = self._noise_buf[:bs, :].normal_()
            else:
                noise = torch.randn_like(mean)
            out = mean + activation_std * noise

            # Return actual KL for proper backpropagation through autograd
            kl = self.kl_divergence()
            return out.to(x.dtype), kl

    def forward_probabilistic(self, input_mean, input_var):
        """Propagate independent Gaussian mean/variance through the linear layer."""
        m = input_mean.to(torch.float32)
        v = input_var.to(torch.float32)

        out_mean = F.linear(m, self.weight_mu, self.bias_mu)

        w_var = (F.softplus(self.weight_rho) + self._tiny).square()
        b_var = (F.softplus(self.bias_rho) + self._tiny).square()

        out_var = (
            F.linear(v, w_var + self.weight_mu.square(), b_var)
            + F.linear(m.square(), w_var)
        )
        return out_mean, out_var.clamp(min=0.0)


def _supports_foreach(device: torch.device) -> bool:
    """torch._foreach_* ops don't work on MPS."""
    return device.type != "mps"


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
        if activation == "npn":
            self.activation = NPNActivation()
        elif activation == "leaky_relu":
            self.activation = nn.LeakyReLU(0.01)
        else:
            raise ValueError("activation must be 'leaky_relu' or 'npn'")
        in_dim = window_size * num_features
        layers = []
        for out_dim in bnn_sizes:
            layers.append(VariationalLayer(in_dim, out_dim, prior_std, rho_init))
            in_dim = out_dim
        self.bnn_layers = nn.ModuleList(layers)
        # Uncertainty calibration scale (set by calibrate_uncertainty)
        self.register_buffer("uncertainty_scale", torch.tensor(1.0))
        # Floor on predicted std (set by calibrate_uncertainty). Prevents
        # overconfident predictions when posterior std collapses near zero.
        self.register_buffer("min_pred_std", torch.tensor(0.0))
        if activation == "npn":
            with torch.no_grad():
                for layer in self.bnn_layers[:-1]:
                    layer.weight_mu.mul_(2.0)
                self.bnn_layers[-1].bias_mu.fill_(0.5)

    def forward(self, x_features, sample=True):
        if x_features.shape[1:] != (self.window_size, self.num_features):
            raise ValueError(f"Expected shape (_, {self.window_size}, {self.num_features})")
        h = x_features.flatten(1)
        total_kl = self.bnn_layers[0]._zero_kl
        for i, layer in enumerate(self.bnn_layers):
            h, kl = layer(h, sample)
            total_kl = total_kl + kl
            if i < len(self.bnn_layers) - 1:
                h = self.activation(h)
        result = {"kl": total_kl}
        if self.likelihood == "gaussian":
            mean, raw_var = h.chunk(2, dim=-1)
            log_var = F.softplus(raw_var).add(_EPS).log()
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
                aleatoric_var = F.softplus(raw_var_mean).add(_EPS)
            else:
                mean = h_mean
                mean_var = h_var
                aleatoric_var = torch.zeros_like(mean)

            total_var = mean_var.clamp(min=0.0) + aleatoric_var.clamp(min=0.0)
            total_std = torch.sqrt(total_var + _EPS) * self.uncertainty_scale
            # Floor prevents overconfident near-zero std predictions after
            # calibration (set by calibrate_uncertainty via CRPS).
            total_std = torch.clamp(total_std, min=self.min_pred_std)
            result = {
                "mean": mean,
                "epistemic_var": mean_var.clamp(min=0.0),
                "aleatoric_var": aleatoric_var.clamp(min=0.0),
                "total_var": total_var,
                "total_std": total_std,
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

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, VariationalLayer):
                m.reset_parameters()

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def kl_divergence(self):
        return sum(layer.kl_divergence() for layer in self.bnn_layers)

    def add_kl_grads(self, scale):
        """Vectorized analytical KL gradient injection across all BNN layers.

        Uses torch._foreach_* ops on CUDA/CPU for fused batched operations.
        Falls back to per-layer loop on MPS where _foreach is unsupported.
        """
        layers = self.bnn_layers
        n = len(layers)
        if n == 0:
            return

        device = layers[0].weight_mu.device
        if not _supports_foreach(device):
            for layer in layers:
                layer._add_kl_grads(scale)
            return

        # Gather per-layer params and cached stds
        weight_mus = [l.weight_mu for l in layers]
        bias_mus = [l.bias_mu for l in layers]
        weight_rhos = [l.weight_rho for l in layers]
        bias_rhos = [l.bias_rho for l in layers]
        w_stds = [l._cached_w_std for l in layers]
        b_stds = [l._cached_b_std for l in layers]
        inv_pvs = [torch.exp(-l.prior_log_var) for l in layers]

        # mu grads: w_mu * inv_pv * scale, b_mu * inv_pv * scale
        inv_pv_scales = torch._foreach_mul(inv_pvs, scale)
        mu_w_grads = torch._foreach_mul(weight_mus, inv_pv_scales)
        mu_b_grads = torch._foreach_mul(bias_mus, inv_pv_scales)

        # rho grads: (inv_pv * std - 1/std) * sigmoid(rho) * scale
        inv_pv_w_stds = torch._foreach_mul(w_stds, inv_pvs)
        recip_w_stds = torch._foreach_reciprocal(w_stds)
        diff_w = torch._foreach_sub(inv_pv_w_stds, recip_w_stds)
        w_sigs = torch._foreach_sigmoid(weight_rhos)
        rho_w_grads = torch._foreach_mul(diff_w, w_sigs)
        rho_w_grads = torch._foreach_mul(rho_w_grads, scale)

        inv_pv_b_stds = torch._foreach_mul(b_stds, inv_pvs)
        recip_b_stds = torch._foreach_reciprocal(b_stds)
        diff_b = torch._foreach_sub(inv_pv_b_stds, recip_b_stds)
        b_sigs = torch._foreach_sigmoid(bias_rhos)
        rho_b_grads = torch._foreach_mul(diff_b, b_sigs)
        rho_b_grads = torch._foreach_mul(rho_b_grads, scale)

        def _ensure(p):
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            return p.grad

        w_mu_grads = [_ensure(p) for p in weight_mus]
        b_mu_grads = [_ensure(p) for p in bias_mus]
        w_rho_grads = [_ensure(p) for p in weight_rhos]
        b_rho_grads = [_ensure(p) for p in bias_rhos]

        torch._foreach_add_(w_mu_grads, mu_w_grads)
        torch._foreach_add_(b_mu_grads, mu_b_grads)
        torch._foreach_add_(w_rho_grads, rho_w_grads)
        torch._foreach_add_(b_rho_grads, rho_b_grads)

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

    def _process_branch(self, x, layers, sample):
        h = x.flatten(1)
        kl = layers[0]._zero_kl
        for i, layer in enumerate(layers):
            h, layer_kl = layer(h, sample)
            kl = kl + layer_kl
            if i < len(layers) - 1:
                h = F.leaky_relu(h, 0.01)
        return h, kl

    def forward(self, x_1m, x_15m, x_1h, sample=True):
        inputs = {"1m": x_1m, "15m": x_15m, "1h": x_1h}
        total_kl = self.encoders[list(self.encoders.keys())[0]][0]._zero_kl
        branch_outputs = []
        for name, layers in self.encoders.items():
            h, kl = self._process_branch(inputs[name], layers, sample)
            branch_outputs.append(h)
            total_kl = total_kl + kl
        h = torch.cat(branch_outputs, dim=1)
        for i, layer in enumerate(self.fusion_layers):
            h, kl = layer(h, sample)
            total_kl = total_kl + kl
            if i < len(self.fusion_layers) - 1:
                h = F.leaky_relu(h, 0.01)
        for i, layer in enumerate(self.head_layers):
            h, kl = layer(h, sample)
            total_kl = total_kl + kl
            if i < len(self.head_layers) - 1:
                h = F.leaky_relu(h, 0.01)
        result = {"kl": total_kl}
        if self.likelihood == "gaussian":
            mean, raw_var = h.chunk(2, dim=-1)
            log_var = F.softplus(raw_var).add(_EPS).log()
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
        """Vectorized KL gradient injection (same approach as BNN)."""
        all_layers = []
        for layers in self.encoders.values():
            all_layers.extend(layers)
        all_layers.extend(self.fusion_layers)
        all_layers.extend(self.head_layers)

        device = all_layers[0].weight_mu.device
        if not _supports_foreach(device):
            for layer in all_layers:
                layer._add_kl_grads(scale)
            return

        weight_mus = [l.weight_mu for l in all_layers]
        bias_mus = [l.bias_mu for l in all_layers]
        weight_rhos = [l.weight_rho for l in all_layers]
        bias_rhos = [l.bias_rho for l in all_layers]
        w_stds = [l._cached_w_std for l in all_layers]
        b_stds = [l._cached_b_std for l in all_layers]
        inv_pvs = [torch.exp(-l.prior_log_var) for l in all_layers]

        inv_pv_scales = torch._foreach_mul(inv_pvs, scale)
        mu_w_grads = torch._foreach_mul(weight_mus, inv_pv_scales)
        mu_b_grads = torch._foreach_mul(bias_mus, inv_pv_scales)

        inv_pv_w_stds = torch._foreach_mul(w_stds, inv_pvs)
        recip_w_stds = torch._foreach_reciprocal(w_stds)
        diff_w = torch._foreach_sub(inv_pv_w_stds, recip_w_stds)
        w_sigs = torch._foreach_sigmoid(weight_rhos)
        rho_w_grads = torch._foreach_mul(torch._foreach_mul(diff_w, w_sigs), scale)

        inv_pv_b_stds = torch._foreach_mul(b_stds, inv_pvs)
        recip_b_stds = torch._foreach_reciprocal(b_stds)
        diff_b = torch._foreach_sub(inv_pv_b_stds, recip_b_stds)
        b_sigs = torch._foreach_sigmoid(bias_rhos)
        rho_b_grads = torch._foreach_mul(torch._foreach_mul(diff_b, b_sigs), scale)

        def _ensure(p):
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            return p.grad

        torch._foreach_add_([_ensure(p) for p in weight_mus], mu_w_grads)
        torch._foreach_add_([_ensure(p) for p in bias_mus], mu_b_grads)
        torch._foreach_add_([_ensure(p) for p in weight_rhos], rho_w_grads)
        torch._foreach_add_([_ensure(p) for p in bias_rhos], rho_b_grads)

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
