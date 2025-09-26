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
        self.register_buffer("prior_var", torch.tensor(prior_std**2, dtype=torch.float32))
        self._init_parameters()

    def _init_parameters(self):
        nn.init.normal_(self.weight_mu, 0, 0.05)
        nn.init.normal_(self.bias_mu, 0, 0.05)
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

        kl = self._stable_kl_divergence()
        return F.linear(x, w, b), kl

    def _stable_kl_divergence(self):
        mu = torch.cat([self.weight_mu.flatten(), self.bias_mu.flatten()])
        unclamped_logvar = torch.cat([self.weight_logvar.flatten(), self.bias_logvar.flatten()])
        var = unclamped_logvar.exp()
        prior_var = self.prior_var

        kl = 0.5 * (
            prior_var.log()
            - unclamped_logvar
            + (var + mu.pow(2)) / prior_var
            - 1
        ).sum()

        return kl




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


class MultiBranchBNN(nn.Module):
    """
    Fully Bayesian multi-branch BNN for multi-timeframe crypto prediction.
    ALL layers are Bayesian (VariationalLayer) - no nn.Linear anywhere.
    """
    def __init__(
        self, 
        branch_configs=None,
        fusion_sizes=None,
        head_sizes=None,
        prior_std=0.3,
        likelihood="gaussian"
    ):
        super().__init__()
        
        if branch_configs is None:
            branch_configs = {
                "1m": {"input_size": 134 * 6, "sizes": [512, 256, 128]},
                "15m": {"input_size": 9 * 6, "sizes": [256, 128, 64]}, 
                "1h": {"input_size": 3 * 6, "sizes": [128, 64, 32]}
            }
        
        if fusion_sizes is None:
            fusion_sizes = [256, 128]
            
        if head_sizes is None:
            head_sizes = [64, 2 if likelihood == "gaussian" else 1]
        
        self.likelihood = likelihood
        self.prior_std = prior_std
        
        fusion_input_size = sum(config["sizes"][-1] for config in branch_configs.values())

        self.encoders = nn.ModuleDict()
        for name, config in branch_configs.items():
            layers = nn.ModuleList()
            in_size = config["input_size"]
            
            for out_size in config["sizes"]:
                layers.append(VariationalLayer(in_size, out_size, prior_std))
                in_size = out_size
                
            self.encoders[name] = layers
        
        self.fusion_layers = nn.ModuleList()
        in_size = fusion_input_size
        
        for out_size in fusion_sizes:
            self.fusion_layers.append(VariationalLayer(in_size, out_size, prior_std))
            in_size = out_size
            
        self.head_layers = nn.ModuleList()
        for out_size in head_sizes:
            self.head_layers.append(VariationalLayer(in_size, out_size, prior_std))
            in_size = out_size
    
    def forward(self, x_1m, x_15m, x_1h, sample=True):
        """
        Forward pass through multi-branch BNN.
        
        Args:
            x_1m: [batch, 134, 6] - 1-minute data
            x_15m: [batch, 9, 6] - 15-minute data  
            x_1h: [batch, 3, 6] - 1-hour data
            sample: bool - whether to sample from posterior
            
        Returns:
            dict with "mean", "log_var" (if Gaussian), and "kl"
        """
        inputs = {"1m": x_1m.flatten(start_dim=1), 
                  "15m": x_15m.flatten(start_dim=1),
                  "1h": x_1h.flatten(start_dim=1)}
        
        total_kl = x_1m.new_tensor(0.0)
        branch_outputs = []
        
        for name, encoder_layers in self.encoders.items():
            h = inputs[name]
            
            for i, layer in enumerate(encoder_layers):
                h, kl = layer(h, sample=sample)
                total_kl += kl
                
                if i < len(encoder_layers) - 1:
                    h = F.leaky_relu(h, negative_slope=0.01)
                    
            branch_outputs.append(h)
        
        fused = torch.cat(branch_outputs, dim=1)

        for i, layer in enumerate(self.fusion_layers):
            fused, kl = layer(fused, sample=sample)
            total_kl += kl
            
            if i < len(self.fusion_layers) - 1:
                fused = F.leaky_relu(fused, negative_slope=0.01)
        
        h = fused
        for i, layer in enumerate(self.head_layers):
            h, kl = layer(h, sample=sample)
            total_kl += kl
            
            if i < len(self.head_layers) - 1:
                h = F.leaky_relu(h, negative_slope=0.01)
        
        result = {"kl": total_kl}

        if self.likelihood == "gaussian":
            if h.shape[-1] != 2:
                raise ValueError(f"Gaussian likelihood requires 2 outputs, got {h.shape[-1]}")
            mean, log_var = h.chunk(2, dim=-1)
            log_var = log_var.clamp(-10.0, 2.0)
            result.update({"mean": mean, "log_var": log_var})
        elif self.likelihood == "mse":
            if h.shape[-1] != 1:
                raise ValueError(f"MSE likelihood requires 1 output, got {h.shape[-1]}")
            result["mean"] = h
        else:
            raise ValueError(f"Unsupported likelihood: {self.likelihood}")
            
        return result
    
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
