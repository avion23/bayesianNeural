#!/usr/bin/env python3
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.normal import Normal
from torch.distributions.kl import kl_divergence
import math

class VariationalLayer(nn.Module):
    def __init__(self, in_features, out_features, prior_std=1.0):
        super().__init__()
        self.weight_mu = nn.Parameter(torch.randn(out_features, in_features) * 0.02)
        self.weight_logvar = nn.Parameter(torch.zeros(out_features, in_features) - 2.0)
        self.bias_mu = nn.Parameter(torch.zeros(out_features))
        self.bias_logvar = nn.Parameter(torch.zeros(out_features) - 2.0)
        self.register_buffer('prior_std', torch.tensor(prior_std, dtype=torch.get_default_dtype()))
        
    def forward(self, x):
        if self.training:
            weight_sigma = torch.exp(0.5 * self.weight_logvar)
            bias_sigma = torch.exp(0.5 * self.bias_logvar)
            weight_eps = torch.randn_like(weight_sigma)
            bias_eps = torch.randn_like(bias_sigma)
            weight = self.weight_mu + weight_eps * weight_sigma
            bias = self.bias_mu + bias_eps * bias_sigma
            weight_prior = Normal(torch.zeros_like(self.weight_mu), self.prior_std)
            bias_prior = Normal(torch.zeros_like(self.bias_mu), self.prior_std)
            weight_post = Normal(self.weight_mu, weight_sigma)
            bias_post = Normal(self.bias_mu, bias_sigma)
            kl_loss = kl_divergence(weight_post, weight_prior).sum() + kl_divergence(bias_post, bias_prior).sum()
        else:
            weight = self.weight_mu
            bias = self.bias_mu
            kl_loss = x.new_tensor(0.0)
        output = F.linear(x, weight, bias)
        return output, kl_loss

class BNN(nn.Module):
    def __init__(self, window_size=512, feature_sizes=None, bnn_sizes=None, prior_std=0.5):
        if window_size <= 0:
            raise ValueError(f"Window size must be positive: {window_size}")
        if feature_sizes is None:
            feature_sizes = [1024, 512]  # Default: 2x, 1x hidden
        if bnn_sizes is None:
            bnn_sizes = [512, 1]
            
        super().__init__()
        self.window_size = window_size
        input_size = window_size * 2
        
        # Build feature layers with tanh+ELU+LayerNorm for optimal BNN performance
        self.feature_layers = nn.ModuleList()
        in_dim = input_size
        for i, out_dim in enumerate(feature_sizes):
            self.feature_layers.append(nn.Linear(in_dim, out_dim))
            
            # First layer uses tanh (bounded, symmetric), others use ELU (smooth, mean-centering)
            if i == 0:
                self.feature_layers.append(nn.Tanh())
            else:
                self.feature_layers.append(nn.ELU(alpha=1.0))
            
            in_dim = out_dim
        
        # Add LayerNorm before variational layers for stable posterior inference
        self.feature_layers.append(nn.LayerNorm(in_dim))
        
        # Build variational layers
        self.bnn_layers = nn.ModuleList()
        for out_dim in bnn_sizes:
            self.bnn_layers.append(VariationalLayer(in_dim, out_dim, prior_std))
            in_dim = out_dim
    
    def forward(self, x_price, x_volume):
        if x_price.shape[1] != self.window_size:
            raise ValueError(f"Price input {x_price.shape[1]} != window_size {self.window_size}")
        if x_volume.shape[1] != self.window_size:
            raise ValueError(f"Volume input {x_volume.shape[1]} != window_size {self.window_size}")
            
        x = torch.cat([x_price, x_volume], dim=1)
        
        # Feature extraction
        h = x
        for layer in self.feature_layers:
            h = layer(h)
        
        # Variational layers
        total_kl = x.new_tensor(0.0)
        for i, layer in enumerate(self.bnn_layers):
            h, kl = layer(h)
            total_kl += kl
            if i < len(self.bnn_layers) - 1:
                h = F.elu(h, alpha=1.0)  # ELU for variational layers
                
        return h.squeeze(-1), total_kl
    
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

# Legacy aliases for compatibility
def PytorchBNN(window_size=512, hidden_size=256):
    return BNN(window_size, feature_sizes=[hidden_size * 2, hidden_size], bnn_sizes=[hidden_size, 1])

def FlexibleBNN(window_size=256, feature_layers=None, bnn_layers=None, prior_std=0.5):
    return BNN(window_size, feature_layers, bnn_layers, prior_std)