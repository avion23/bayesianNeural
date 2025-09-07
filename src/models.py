import torch
import torch.nn as nn
import torch.nn.functional as F


class VariationalLayer(nn.Module):
    def __init__(self, in_features, out_features, prior_std=1.0):
        super().__init__()
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_logvar = nn.Parameter(torch.empty(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.zeros(out_features))
        self.bias_logvar = nn.Parameter(torch.empty(out_features))
        self.register_buffer("prior_var", torch.tensor(prior_std**2))
        self._init_parameters()

    def _init_parameters(self):
        nn.init.kaiming_normal_(self.weight_mu, nonlinearity="leaky_relu")
        nn.init.constant_(self.weight_logvar, -5.0)
        nn.init.constant_(self.bias_logvar, -5.0)

    def forward(self, x, sample=True):
        if not sample:
            return F.linear(x, self.weight_mu, self.bias_mu), x.new_tensor(0.0)

        weight_logvar_clamped = self.weight_logvar.clamp(-10.0, 2.5)
        bias_logvar_clamped = self.bias_logvar.clamp(-10.0, 2.5)

        w_std = (0.5 * weight_logvar_clamped).exp()
        b_std = (0.5 * bias_logvar_clamped).exp()

        w = self.weight_mu + torch.randn_like(w_std) * w_std
        b = self.bias_mu + torch.randn_like(b_std) * b_std

        kl = self._stable_kl_divergence(weight_logvar_clamped, bias_logvar_clamped)
        return F.linear(x, w, b), kl

    def _stable_kl_divergence(self, weight_logvar, bias_logvar):
        w_var = weight_logvar.exp()
        b_var = bias_logvar.exp()
        prior_var = self.prior_var

        w_kl = (
            0.5
            * (
                prior_var.log()
                - weight_logvar
                + (w_var + self.weight_mu.pow(2)) / prior_var
                - 1
            ).sum()
        )

        b_kl = (
            0.5
            * (
                prior_var.log()
                - bias_logvar
                + (b_var + self.bias_mu.pow(2)) / prior_var
                - 1
            ).sum()
        )

        return w_kl + b_kl


class BNN(nn.Module):
    def __init__(
        self, window_size=512, bnn_sizes=None, prior_std=0.5, likelihood="gaussian", num_features=5
    ):
        super().__init__()

        if likelihood == "mse":
            output_dim = 1
        elif likelihood == "gaussian":
            output_dim = 2
        else:
            raise ValueError(
                f"Unsupported likelihood for pure BNN: {likelihood}. Use 'mse' or 'gaussian'."
            )

        if bnn_sizes is None:
            bnn_sizes = [512, 256, output_dim]
        else:
            if bnn_sizes[-1] != output_dim:
                raise ValueError(
                    f"Last BNN layer output dimension ({bnn_sizes[-1]}) must match "
                    f"required output for '{likelihood}' likelihood ({output_dim})."
                )

        self.window_size = window_size
        self.num_features = num_features
        self.likelihood = likelihood
        self.input_dim = window_size * num_features

        self.bnn_layers = nn.ModuleList()
        in_dim = self.input_dim
        for i, out_dim in enumerate(bnn_sizes):
            self.bnn_layers.append(VariationalLayer(in_dim, out_dim, prior_std))
            in_dim = out_dim

    def forward(self, x_features, sample=True):
        expected_shape = (self.window_size, self.num_features)
        if x_features.shape[1:] != expected_shape:
            raise ValueError(
                f"Input shape {x_features.shape[1:]} doesn't match expected {expected_shape}"
            )

        x = x_features.flatten(start_dim=1)

        h = x
        total_kl = x.new_tensor(0.0)
        for i, layer in enumerate(self.bnn_layers):
            h, kl = layer(h, sample=sample)
            total_kl += kl
            if i < len(self.bnn_layers) - 1:
                h = F.leaky_relu(h, negative_slope=0.01)

        result = {"kl": total_kl}

        if self.likelihood == "gaussian":
            if h.shape[-1] != 2:
                raise ValueError(
                    f"Gaussian likelihood requires exactly 2 outputs, got {h.shape[-1]}"
                )
            mean, log_var = h.chunk(2, dim=-1)
            result.update({"mean": mean, "log_var": log_var})
        elif self.likelihood == "mse":
            if h.shape[-1] != 1:
                raise ValueError(
                    f"MSE likelihood requires exactly 1 output, got {h.shape[-1]}"
                )
            result["mean"] = h
        else:
            raise ValueError(f"Unsupported likelihood: {self.likelihood}")

        return result

    def reset_parameters(self):
        for m in self.modules():
            if hasattr(m, '_init_parameters'):
                m._init_parameters()

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
