import torch
import torch.nn as nn
import torch.nn.functional as F
import math
class VariationalLayer(nn.Module):
    def __init__(self, in_features, out_features, prior_std=1.0):
        super().__init__()
        self.weight_mu = nn.Parameter(torch.randn(out_features, in_features) * 0.02)
        self.weight_logvar = nn.Parameter(torch.full((out_features, in_features), -2.0))
        self.bias_mu = nn.Parameter(torch.zeros(out_features))
        self.bias_logvar = nn.Parameter(torch.full((out_features,), -2.0))
        self.register_buffer("prior_var", torch.tensor(prior_std ** 2))

    def forward(self, x, sample=True):
        if not sample:
            return F.linear(x, self.weight_mu, self.bias_mu), torch.tensor(0.0, device=x.device)

        # Posterior stds
        w_logvar = self.weight_logvar.clamp(-10, 10)
        b_logvar = self.bias_logvar.clamp(-10, 10)
        w_std, b_std = (0.5 * w_logvar).exp(), (0.5 * b_logvar).exp()

        # Reparameterized sample
        w_eps = torch.randn_like(w_std)
        b_eps = torch.randn_like(b_std)
        w = self.weight_mu + w_eps * w_std
        b = self.bias_mu + b_eps * b_std

        # Correct KL (q||p) for Gaussian
        w_var = w_logvar.exp()
        b_var = b_logvar.exp()
        prior_var = self.prior_var

        wkl = 0.5 * (((w_var + self.weight_mu.pow(2)) / prior_var)
                     - 1.0 + (prior_var.log() - w_logvar)).sum()

        bkl = 0.5 * (((b_var + self.bias_mu.pow(2)) / prior_var)
                     - 1.0 + (prior_var.log() - b_logvar)).sum()

        return F.linear(x, w, b), wkl + bkl
class BNN(nn.Module):
    def __init__(self, window_size=512, bnn_sizes=None, prior_std=0.5, 
                 likelihood="gaussian", predict_volatility=True):
        super().__init__()
        if bnn_sizes is None:
            bnn_sizes = [512, 256, 2 if likelihood == "gaussian"
                         else 3 if likelihood == "student-t"
                         else 1]

        self.window_size, self.likelihood, self.predict_volatility = window_size, likelihood, predict_volatility
        
        self.price_proj = nn.Linear(window_size, 512)
        self.volume_proj = nn.Linear(window_size, 512)
        self.feature_layer = nn.Sequential(
            nn.Linear(1024, 512),
            nn.LeakyReLU(0.01)
        )

        self.main_bnn_layers = nn.ModuleList(
            [VariationalLayer(512 if i==0 else bnn_sizes[i-1], out, prior_std)
             for i, out in enumerate(bnn_sizes)]
        )
        if predict_volatility:
            vol_sizes = [256, 128, 1]
            self.vol_bnn_layers = nn.ModuleList(
                [VariationalLayer(512 if i==0 else vol_sizes[i-1], out, prior_std)
                 for i, out in enumerate(vol_sizes)]
            )
    
    def forward(self, x_price, x_volume, sample=True):
        if x_price.shape[1] != self.window_size or x_volume.shape[1] != self.window_size:
            raise ValueError(f"Input dimensions don't match window_size {self.window_size}")
            
        price_features = self.price_proj(x_price)
        volume_features = self.volume_proj(x_volume)
        combined = torch.cat([price_features, volume_features], dim=1)
        h = self.feature_layer(combined)
        
        main_h = h
        main_kl = 0.0
        for i, layer in enumerate(self.main_bnn_layers):
            main_h, kl = layer(main_h, sample=sample)
            main_kl += kl
            if i < len(self.main_bnn_layers) - 1:
                main_h = F.leaky_relu(main_h, negative_slope=0.01)
        vol_pred = None
        vol_kl = 0.0
        if self.predict_volatility:
            vol_h = h
            for i, layer in enumerate(self.vol_bnn_layers):
                vol_h, kl = layer(vol_h, sample=sample)
                vol_kl += kl
                if i < len(self.vol_bnn_layers) - 1:
                    vol_h = F.leaky_relu(vol_h, negative_slope=0.01)
            vol_pred = vol_h.squeeze(-1)
        
        result = {"kl": main_kl + vol_kl}
        
        if self.likelihood == "student-t":
            if main_h.shape[-1] != 3:
                raise ValueError(f"Student-t likelihood requires exactly 3 outputs, got {main_h.shape[-1]}")
            mean, log_scale, log_df = main_h.chunk(3, dim=-1)
            result.update({
                "mean": mean.squeeze(-1),
                "log_scale": log_scale.squeeze(-1), 
                "log_df": log_df.squeeze(-1)
            })
        elif self.likelihood == "gaussian":
            if main_h.shape[-1] != 2:
                raise ValueError(f"Gaussian likelihood requires exactly 2 outputs, got {main_h.shape[-1]}")
            mean, log_var = main_h.chunk(2, dim=-1)
            result.update({"mean": mean.squeeze(-1), "log_var": log_var.squeeze(-1)})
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