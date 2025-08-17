import torch
import random
import numpy as np
import json
import time
import logging
from datetime import datetime
def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
def setup_mps_device():
    if torch.backends.mps.is_available():
        device = torch.device('mps')
        print("Using MPS acceleration on Apple Silicon")
        return device
    else:
        raise RuntimeError("MPS not available. This system requires Apple Silicon.")
def elbo_loss(prediction, target, kl_div, dataset_size, beta=1.0):
    mse = torch.nn.functional.mse_loss(prediction, target, reduction='mean')
    return mse + beta * kl_div / dataset_size
def gaussian_nll_loss(pred_mean, pred_log_var, target, kl_div, dataset_size, beta=1.0):
    pred_log_var = torch.clamp(pred_log_var, -5, 5)
    pred_var = torch.exp(pred_log_var)
    
    pred_var = torch.clamp(pred_var, min=1e-4, max=100.0)
    nll = 0.5 * (torch.log(pred_var) + (target - pred_mean)**2 / pred_var)
    nll = nll.mean()
    
    scaled_kl = beta * kl_div / dataset_size
    
    return nll + scaled_kl
def student_t_nll_loss(pred_mean, pred_log_scale, pred_log_df, target, kl_div, dataset_size, beta=1.0):
    # Ensure float32 for MPS compatibility
    pred_scale = torch.clamp(torch.nn.functional.softplus(pred_log_scale) + 1e-4, min=1e-4, max=100.0).float()
    pred_df = torch.clamp(torch.nn.functional.softplus(pred_log_df) + 2.1, min=2.1, max=100.0).float()
    
    diff = (target - pred_mean).float()
    
    # Force float32 for all operations to avoid MPS float64 issues
    pi_tensor = torch.tensor(torch.pi, dtype=torch.float32, device=pred_df.device)
    log_norm = (torch.lgamma((pred_df + 1) / 2).float() - torch.lgamma(pred_df / 2).float() - 
               0.5 * torch.log(pi_tensor * pred_df) - torch.log(pred_scale))
    nll = (-log_norm + 0.5 * (pred_df + 1) * torch.log1p(diff**2 / (pred_df * pred_scale**2))).float()
    nll = nll.mean()
    
    if torch.isnan(nll) or torch.isinf(nll):
        nll = torch.nn.functional.mse_loss(pred_mean, target)
    
    return nll + beta * kl_div / dataset_size
def log_config(config, log_file='progress.json'):
    try:
        with open(log_file, 'w') as f:
            json.dump({
                **config,
                'start_time': datetime.now().isoformat()
            }, f, indent=2)
    except Exception as e:
        logging.warning(f"Could not save config: {e}")
def smooth_kl_annealing(step, total_steps, min_beta=1e-6, max_beta=0.01, schedule_type='sigmoid'):
    import math
    progress = step / max(1, total_steps)
    
    if schedule_type == 'sigmoid':
        midpoint = 0.5
        steepness = 10.0
        beta_factor = 1 / (1 + math.exp(-steepness * (progress - midpoint)))
    elif schedule_type == 'cosine':
        beta_factor = 0.5 * (1 - math.cos(math.pi * progress))
    else:
        beta_factor = progress
    
    return min_beta + (max_beta - min_beta) * beta_factor
def validate_data_schema(data):
    required_cols = ['open', 'volume']
    missing_cols = [col for col in required_cols if col not in data.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    if data['open'].isna().any():
        raise ValueError("Open price contains NaN values")
    if data['volume'].isna().any():
        raise ValueError("Volume contains NaN values")
    if (data['open'] <= 0).any():
        raise ValueError("Open price contains non-positive values")
    if (data['volume'] < 0).any():
        raise ValueError("Volume contains negative values")