import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Final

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
    log_q = torch.log(torch.as_tensor(q, device=mu.device, dtype=mu.dtype))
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
    def __init__(self, in_features, out_features, prior_std=1.0, rho_init=-3.0):
        super().__init__()
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_rho = nn.Parameter(torch.empty(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_rho = nn.Parameter(torch.empty(out_features))
        prior_var = torch.tensor(prior_std**2, dtype=torch.float32)
        self.register_buffer("prior_var", prior_var)
        self.register_buffer("prior_log_var", prior_var.log())
        self.rho_init = rho_init
        self._tiny = torch.finfo(torch.float32).tiny
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight_mu)
        nn.init.normal_(self.bias_mu, 0.0, 0.05)
        nn.init.constant_(self.weight_rho, self.rho_init)
        nn.init.constant_(self.bias_rho, self.rho_init)

    def _compute_var(self):
        weight_std = F.softplus(self.weight_rho) + self._tiny
        bias_std = F.softplus(self.bias_rho) + self._tiny
        weight_var = weight_std.square()
        bias_var = bias_std.square()
        self._cached_weight_std = weight_std.detach()
        self._cached_bias_std = bias_std.detach()
        return weight_var, bias_var

    def kl_divergence(self):
        weight_var, bias_var = self._compute_var()
        weight_logvar = weight_var.clamp(min=_EPS).log()
        bias_logvar = bias_var.clamp(min=_EPS).log()
        kl_weights = 0.5 * (
            self.prior_log_var
            - weight_logvar
            + (weight_var + self.weight_mu.square()) / self.prior_var
            - 1.0
        )
        kl_bias = 0.5 * (
            self.prior_log_var
            - bias_logvar
            + (bias_var + self.bias_mu.square()) / self.prior_var
            - 1.0
        )
        return kl_weights.sum() + kl_bias.sum()

    @staticmethod
    def _accum_grad(param, grad):
        if param.grad is None:
            param.grad = grad.reshape_as(param)
        else:
            param.grad.add_(grad)

    def _add_kl_grads(self, scale):
        with torch.no_grad():
            if not hasattr(self, "_cached_weight_std"):
                self._compute_var()
            inv_prior_var = self.prior_var.reciprocal()
            self._accum_grad(self.weight_mu, self.weight_mu * inv_prior_var * scale)
            self._accum_grad(self.bias_mu, self.bias_mu * inv_prior_var * scale)

            weight_sigmoid = torch.sigmoid(self.weight_rho)
            bias_sigmoid = torch.sigmoid(self.bias_rho)
            weight_std = self._cached_weight_std
            bias_std = self._cached_bias_std
            weight_grad = (inv_prior_var * weight_std - weight_std.reciprocal()) * weight_sigmoid * scale
            bias_grad = (inv_prior_var * bias_std - bias_std.reciprocal()) * bias_sigmoid * scale
            self._accum_grad(self.weight_rho, weight_grad)
            self._accum_grad(self.bias_rho, bias_grad)

    def forward(self, x, sample=True):
        with torch.autocast(device_type=x.device.type, enabled=False):
            weight_var, bias_var = self._compute_var()
            kl = torch.zeros((), device=x.device, dtype=torch.float32)
            mean = F.linear(x, self.weight_mu, self.bias_mu)
            if not sample:
                return mean.to(x.dtype), kl
            activation_var = F.linear(x.square(), weight_var, bias_var)
            activation_std = torch.sqrt(activation_var.clamp(min=0) + self._tiny)
            return (mean + activation_std * torch.randn_like(mean)).to(x.dtype), kl

    def forward_probabilistic(self, input_mean, input_var):
        """Propagate independent Gaussian mean/variance through the linear layer."""
        m = input_mean.to(torch.float32)
        v = input_var.to(torch.float32)
        weight_var = (F.softplus(self.weight_rho) + self._tiny).square()
        bias_var = (F.softplus(self.bias_rho) + self._tiny).square()

        out_mean = F.linear(m, self.weight_mu, self.bias_mu)
        out_var = (
            F.linear(v, weight_var + self.weight_mu.square(), bias_var)
            + F.linear(m.square(), weight_var)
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
        if activation == "npn":
            with torch.no_grad():
                for layer in self.bnn_layers[:-1]:
                    layer.weight_mu.mul_(2.0)
                self.bnn_layers[-1].bias_mu.fill_(0.5)

    def forward(self, x_features, sample=True):
        if x_features.shape[1:] != (self.window_size, self.num_features):
            raise ValueError(f"Expected shape (_, {self.window_size}, {self.num_features})")
        h = x_features.flatten(1)
        total_kl = torch.tensor(0.0, device=h.device, dtype=h.dtype)
        for i, layer in enumerate(self.bnn_layers):
            h, kl = layer(h, sample)
            total_kl += kl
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
        """Single-pass analytical epistemic uncertainty for NPN models.

        The prediction mean path is exact under diagonal Gaussian assumptions.
        For gaussian likelihood, aleatoric variance uses the deterministic
        variance head evaluated at the propagated raw variance mean.
        """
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
            result = {
                "mean": mean,
                "epistemic_var": mean_var.clamp(min=0.0),
                "aleatoric_var": aleatoric_var.clamp(min=0.0),
                "total_var": total_var,
                "total_std": torch.sqrt(total_var + _EPS),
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
        for layer in self.bnn_layers:
            layer._add_kl_grads(scale)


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

    def _process_branch(self, x, layers, sample):
        h = x.flatten(1)
        kl = torch.tensor(0.0, device=h.device, dtype=h.dtype)
        for i, layer in enumerate(layers):
            h, layer_kl = layer(h, sample)
            kl += layer_kl
            if i < len(layers) - 1:
                h = F.leaky_relu(h, 0.01)
        return h, kl

    def forward(self, x_1m, x_15m, x_1h, sample=True):
        inputs = {"1m": x_1m, "15m": x_15m, "1h": x_1h}
        total_kl = torch.tensor(0.0, device=x_1m.device, dtype=x_1m.dtype)
        branch_outputs = []
        for name, layers in self.encoders.items():
            h, kl = self._process_branch(inputs[name], layers, sample)
            branch_outputs.append(h)
            total_kl += kl
        h = torch.cat(branch_outputs, dim=1)
        for i, layer in enumerate(self.fusion_layers):
            h, kl = layer(h, sample)
            total_kl += kl
            if i < len(self.fusion_layers) - 1:
                h = F.leaky_relu(h, 0.01)
        for i, layer in enumerate(self.head_layers):
            h, kl = layer(h, sample)
            total_kl += kl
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
