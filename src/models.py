import torch
import torch.nn as nn
import torch.nn.functional as F
import math
class VariationalLayer(nn.Module):
    def __init__(self, in_features, out_features, prior_std=1.0):
        super().__init__()
        self.weight_mu = nn.Parameter(torch.randn(out_features, in_features) * 0.02)
        self.weight_logvar = nn.Parameter(torch.zeros(out_features, in_features) - 2.0)
        self.bias_mu = nn.Parameter(torch.zeros(out_features))
        self.bias_logvar = nn.Parameter(torch.zeros(out_features) - 2.0)
        self.register_buffer('prior_std', torch.tensor(prior_std))
        
    def forward(self, x, sample=True):
        if sample:
            weight_sigma = torch.exp(0.5 * self.weight_logvar)
            bias_sigma = torch.exp(0.5 * self.bias_logvar)
            weight_eps = torch.randn_like(weight_sigma)
            bias_eps = torch.randn_like(bias_sigma)
            weight = self.weight_mu + weight_eps * weight_sigma
            bias = self.bias_mu + bias_eps * bias_sigma
            
            prior_std_sq = self.prior_std.to(self.weight_mu.device) ** 2
            weight_kl = 0.5 * (weight_sigma**2 / prior_std_sq + self.weight_mu**2 / prior_std_sq - 1 - torch.log(weight_sigma**2 / prior_std_sq)).sum()
            bias_kl = 0.5 * (bias_sigma**2 / prior_std_sq + self.bias_mu**2 / prior_std_sq - 1 - torch.log(bias_sigma**2 / prior_std_sq)).sum()
            kl_loss = weight_kl + bias_kl
        else:
            weight = self.weight_mu
            bias = self.bias_mu
            kl_loss = torch.zeros(1, device=x.device)
        output = F.linear(x, weight, bias)
        return output, kl_loss
class BNN(nn.Module):
    def __init__(self, window_size=512, feature_sizes=None, bnn_sizes=None, prior_std=0.5, likelihood="gaussian", predict_volatility=True):
        if window_size <= 0:
            raise ValueError(f"Window size must be positive: {window_size}")
        if feature_sizes is None:
            feature_sizes = [1024, 512]
        if bnn_sizes is None:
            if likelihood == "student-t":
                bnn_sizes = [512, 3]  
            elif likelihood == "gaussian":
                bnn_sizes = [512, 2]
            else:
                bnn_sizes = [512, 1]
            
        super().__init__()
        self.window_size = window_size
        self.likelihood = likelihood
        self.predict_volatility = predict_volatility
        input_size = window_size * 2
        
        
        self.feature_layers = nn.ModuleList()
        in_dim = input_size
        for out_dim in feature_sizes:
            self.feature_layers.extend([
                nn.Linear(in_dim, out_dim), 
                nn.LeakyReLU(negative_slope=0.01)
            ])
            in_dim = out_dim
        
        
        self.main_bnn_layers = nn.ModuleList()
        main_in_dim = in_dim
        for out_dim in bnn_sizes:
            self.main_bnn_layers.append(VariationalLayer(main_in_dim, out_dim, prior_std))
            main_in_dim = out_dim
        
        
        if predict_volatility:
            self.vol_bnn_layers = nn.ModuleList()
            vol_in_dim = in_dim
            
            vol_sizes = [256, 1]  
            for out_dim in vol_sizes:
                self.vol_bnn_layers.append(VariationalLayer(vol_in_dim, out_dim, prior_std))
                vol_in_dim = out_dim
    
    def forward(self, x_price, x_volume, sample=True):
        if x_price.shape[1] != self.window_size:
            raise ValueError(f"Price input {x_price.shape[1]} != window_size {self.window_size}")
        if x_volume.shape[1] != self.window_size:
            raise ValueError(f"Volume input {x_volume.shape[1]} != window_size {self.window_size}")
            
        x = torch.cat([x_price, x_volume], dim=1)
        
        
        h = x
        for layer in self.feature_layers:
            h = layer(h)
        
        
        main_h = h
        main_kl = torch.zeros(1, device=x.device)
        for i, layer in enumerate(self.main_bnn_layers):
            main_h, kl = layer(main_h, sample=sample)
            main_kl += kl
            if i < len(self.main_bnn_layers) - 1:
                main_h = F.leaky_relu(main_h, negative_slope=0.01)
        
        
        vol_pred = None
        vol_kl = torch.zeros(1, device=x.device)
        if self.predict_volatility:
            vol_h = h
            for i, layer in enumerate(self.vol_bnn_layers):
                vol_h, kl = layer(vol_h, sample=sample)
                vol_kl += kl
                if i < len(self.vol_bnn_layers) - 1:
                    vol_h = F.leaky_relu(vol_h, negative_slope=0.01)
            vol_pred = vol_h.squeeze(-1)
        
        total_kl = main_kl + vol_kl
        
        
        result = {"kl": total_kl}
        
        if self.likelihood == "student-t":
            if main_h.shape[-1] >= 3:
                mean, log_scale, log_df = main_h.chunk(3, dim=-1)
                result.update({
                    "mean": mean.squeeze(-1),
                    "log_scale": log_scale.squeeze(-1), 
                    "log_df": log_df.squeeze(-1)
                })
            else:
                mean = main_h[:, 0] if main_h.shape[-1] > 0 else main_h.squeeze(-1)
                log_scale = main_h[:, 1] if main_h.shape[-1] > 1 else torch.zeros_like(mean)
                log_df = torch.ones_like(mean) * 1.0
                result.update({"mean": mean, "log_scale": log_scale, "log_df": log_df})
        elif self.likelihood == "gaussian":
            if main_h.shape[-1] == 2:
                mean, log_var = main_h.chunk(2, dim=-1)
                result.update({"mean": mean.squeeze(-1), "log_var": log_var.squeeze(-1)})
            else:
                result.update({"mean": main_h.squeeze(-1), "log_var": torch.zeros_like(main_h.squeeze(-1))})
        else:
            result["mean"] = main_h.squeeze(-1)
        
        if self.predict_volatility:
            result["volatility"] = vol_pred
            
        return result
    
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
def PytorchBNN(window_size=512, hidden_size=256, likelihood="gaussian"):
    return BNN(window_size, feature_sizes=[hidden_size * 2, hidden_size], 
               bnn_sizes=[hidden_size, 2 if likelihood == "gaussian" else (3 if likelihood == "student-t" else 1)], likelihood=likelihood)
def FlexibleBNN(window_size=256, feature_sizes=None, bnn_sizes=None, prior_std=0.5, likelihood="gaussian"):
    return BNN(window_size, feature_sizes, bnn_sizes, prior_std, likelihood)