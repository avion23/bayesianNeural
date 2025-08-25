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
            return F.linear(x, self.weight_mu, self.bias_mu), 0.0
        
        ws, bs = torch.exp(0.5 * self.weight_logvar), torch.exp(0.5 * self.bias_logvar)
        we, be = torch.randn_like(ws), torch.randn_like(bs)
        w, b = self.weight_mu.addcmul(we, ws), self.bias_mu.addcmul(be, bs)
        
        w2, b2 = self.weight_mu.square(), self.bias_mu.square()
        ws2, bs2 = ws.square(), bs.square()
        wkl = 0.5 * ((ws2 / self.prior_var) + (w2 / self.prior_var) - 1 - (ws2 / self.prior_var).log()).sum()
        bkl = 0.5 * ((bs2 / self.prior_var) + (b2 / self.prior_var) - 1 - (bs2 / self.prior_var).log()).sum()
        
        return F.linear(x, w, b), wkl + bkl
class BNN(nn.Module):
    def __init__(self, window_size=512, feature_sizes=None, bnn_sizes=None,
                 prior_std=0.5, likelihood="gaussian", predict_volatility=True,
                 conv_channels=None, kernel_size=3):
        super().__init__()
        if feature_sizes is None: 
            feature_sizes = [1024, 512]
        if bnn_sizes is None:
            bnn_sizes = [512, 256, 2 if likelihood == "gaussian" 
                         else 3 if likelihood == "student-t" 
                         else 1]
        if conv_channels is None: 
            conv_channels = [64, 128, 256]

        self.window_size, self.likelihood, self.predict_volatility = window_size, likelihood, predict_volatility

        layers, in_ch = [], 2
        for i, out_ch in enumerate(conv_channels):
            stride = 2 if i > 0 else 1
            layers += [
                nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size,
                          stride=stride, padding=kernel_size//2),
                nn.LeakyReLU(0.01)
            ]
            in_ch = out_ch
        self.conv = nn.Sequential(*layers)

        test = torch.zeros(1, 2, window_size)
        conv_out = self.conv(test)
        conv_out_dim = conv_out.numel()

        feats, in_dim = [], conv_out_dim
        for out_dim in feature_sizes:
            feats += [nn.Linear(in_dim, out_dim), nn.LeakyReLU(0.01)]
            in_dim = out_dim
        self.feature_layers = nn.Sequential(*feats)

        self.main_bnn_layers = nn.ModuleList(
            [VariationalLayer(in_dim if i==0 else bnn_sizes[i-1], out, prior_std)
             for i, out in enumerate(bnn_sizes)]
        )
        if predict_volatility:
            vol_sizes = [256, 128, 1]
            self.vol_bnn_layers = nn.ModuleList(
                [VariationalLayer(in_dim if i==0 else vol_sizes[i-1], out, prior_std)
                 for i, out in enumerate(vol_sizes)]
            )
    
    def forward(self, x_price, x_volume, sample=True):
        if x_price.shape[1] != self.window_size or x_volume.shape[1] != self.window_size:
            raise ValueError(f"Input dimensions don't match window_size {self.window_size}")
            
        x = torch.stack([x_price, x_volume], 1)
        h = self.conv(x)
        h = h.reshape(h.size(0), -1).contiguous()
        h = self.feature_layers(h)
        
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