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
        self.register_buffer('prior_std', torch.tensor(prior_std))
        
    def forward(self, x):
        if self.training:
            weight_sigma = torch.exp(0.5 * self.weight_logvar)
            bias_sigma = torch.exp(0.5 * self.bias_logvar)
            weight_eps = torch.randn_like(weight_sigma)
            bias_eps = torch.randn_like(bias_sigma)
            weight = self.weight_mu + weight_eps * weight_sigma
            bias = self.bias_mu + bias_eps * bias_sigma
            weight_prior = Normal(torch.zeros_like(self.weight_mu), self.prior_std.to(self.weight_mu.device))
            bias_prior = Normal(torch.zeros_like(self.bias_mu), self.prior_std.to(self.bias_mu.device))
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
    def __init__(self, window_size=512, feature_sizes=None, bnn_sizes=None, prior_std=0.5, predict_variance=True, use_student_t=False):
        if window_size <= 0:
            raise ValueError(f"Window size must be positive: {window_size}")
        if feature_sizes is None:
            feature_sizes = [1024, 512]  # Default: 2x, 1x hidden
        if bnn_sizes is None:
            if use_student_t:
                bnn_sizes = [512, 3]  # 3 outputs for Student-t: mean, log_scale, log_df
            else:
                bnn_sizes = [512, 2 if predict_variance else 1]  # 2 outputs for mean + log_var
            
        super().__init__()
        self.window_size = window_size
        self.predict_variance = predict_variance
        self.use_student_t = use_student_t
        input_size = window_size * 2
        
        self.feature_layers = nn.ModuleList()
        in_dim = input_size
        for out_dim in feature_sizes:
            self.feature_layers.extend([
                nn.Linear(in_dim, out_dim), 
                nn.LeakyReLU(negative_slope=0.01)
            ])
            in_dim = out_dim
        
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
        
        h = x
        for layer in self.feature_layers:
            h = layer(h)
        
        total_kl = x.new_tensor(0.0)
        for i, layer in enumerate(self.bnn_layers):
            h, kl = layer(h)
            total_kl += kl
            if i < len(self.bnn_layers) - 1:
                h = F.leaky_relu(h, negative_slope=0.01)
        
        if self.use_student_t:
            if h.shape[-1] >= 3:
                mean, log_scale, log_df = h.chunk(3, dim=-1)
                return mean.squeeze(-1), log_scale.squeeze(-1), log_df.squeeze(-1), total_kl
            else:
                mean = h[:, 0] if h.shape[-1] > 0 else h.squeeze(-1)
                log_scale = h[:, 1] if h.shape[-1] > 1 else torch.zeros_like(mean)
                log_df = torch.ones_like(mean) * 1.0
                return mean, log_scale, log_df, total_kl
        elif self.predict_variance:
            if h.shape[-1] == 2:
                mean, log_var = h.chunk(2, dim=-1)
                return mean.squeeze(-1), log_var.squeeze(-1), total_kl
            else:
                return h.squeeze(-1), torch.zeros_like(h.squeeze(-1)), total_kl
        else:
            return h.squeeze(-1), total_kl
    
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def PytorchBNN(window_size=512, hidden_size=256, predict_variance=True):
    return BNN(window_size, feature_sizes=[hidden_size * 2, hidden_size], 
               bnn_sizes=[hidden_size, 2 if predict_variance else 1], predict_variance=predict_variance)

def FlexibleBNN(window_size=256, feature_layers=None, bnn_layers=None, prior_std=0.5, predict_variance=True):
    return BNN(window_size, feature_layers, bnn_layers, prior_std, predict_variance)