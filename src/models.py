import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Final

_EPS: Final = 1e-6


class VariationalLayer(nn.Module):
    def __init__(self, in_features, out_features, prior_std=1.0):
        super().__init__()
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_rho = nn.Parameter(torch.empty(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_rho = nn.Parameter(torch.empty(out_features))
        prior_var = torch.tensor(prior_std**2, dtype=torch.float32)
        self.register_buffer("prior_var", prior_var)
        self.register_buffer("prior_log_var", prior_var.log())
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight_mu)
        nn.init.normal_(self.bias_mu, 0.0, 0.05)
        nn.init.constant_(self.weight_rho, -5.0)
        nn.init.constant_(self.bias_rho, -5.0)


    def forward(self, x, sample=True):
        with torch.autocast(device_type=x.device.type, enabled=False):
            weight_std = F.softplus(self.weight_rho)
            bias_std = F.softplus(self.bias_rho)
            weight_var = weight_std.square()
            bias_var = bias_std.square()
            weight_logvar = weight_var.clamp(min=_EPS).log()
            bias_logvar = bias_var.clamp(min=_EPS).log()
            kl_weights = 0.5 * (self.prior_log_var - weight_logvar + (weight_var + self.weight_mu.square()) / self.prior_var - 1.0)
            kl_bias = 0.5 * (self.prior_log_var - bias_logvar + (bias_var + self.bias_mu.square()) / self.prior_var - 1.0)
            kl = kl_weights.sum() + kl_bias.sum()
            mean = F.linear(x, self.weight_mu, self.bias_mu)
            if not sample:
                return mean.to(x.dtype), kl
            activation_var = F.linear(x.square(), weight_var, bias_var)
            activation_std = torch.sqrt(activation_var.clamp(min=0) + _EPS)
            return (mean + activation_std * torch.randn_like(mean)).to(x.dtype), kl


class BNN(nn.Module):
    def __init__(self, window_size=512, bnn_sizes=None, prior_std=0.5, likelihood="gaussian", num_features=5, dataset_size=1):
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
        in_dim = window_size * num_features
        layers = []
        for out_dim in bnn_sizes:
            layers.append(VariationalLayer(in_dim, out_dim, prior_std))
            in_dim = out_dim
        self.bnn_layers = nn.ModuleList(layers)

    def forward(self, x_features, sample=True):
        if x_features.shape[1:] != (self.window_size, self.num_features):
            raise ValueError(f"Expected shape (_, {self.window_size}, {self.num_features})")
        h = x_features.flatten(1)
        total_kl = torch.tensor(0.0, device=h.device, dtype=h.dtype)
        for i, layer in enumerate(self.bnn_layers):
            h, kl = layer(h, sample)
            total_kl += kl
            if i < len(self.bnn_layers) - 1:
                h = F.leaky_relu(h, 0.01)
        result = {"kl": total_kl}
        if self.likelihood == "gaussian":
            mean, raw_var = h.chunk(2, dim=-1)
            log_var = F.softplus(raw_var).add(_EPS).log()
            result.update({"mean": mean, "log_var": log_var})
        else:
            result["mean"] = h
        return result

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, VariationalLayer):
                m.reset_parameters()

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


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