#!/usr/bin/env python3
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
    """Enhanced ELBO loss with aleatoric uncertainty and stability safeguards"""
    # More conservative clamping to prevent variance collapse/explosion
    pred_log_var = torch.clamp(pred_log_var, -5, 5)  # Tighter bounds for stability
    pred_var = torch.exp(pred_log_var)
    
    # Add minimum variance threshold to prevent collapse
    pred_var = torch.clamp(pred_var, min=1e-4, max=100.0)
    
    # Gaussian negative log-likelihood with numerical stability
    nll = 0.5 * (torch.log(pred_var) + (target - pred_mean)**2 / pred_var)
    nll = nll.mean()
    
    # Apply more conservative KL scaling
    scaled_kl = beta * kl_div / dataset_size
    
    return nll + scaled_kl

def student_t_nll_loss(pred_mean, pred_log_scale, pred_log_df, target, kl_div, dataset_size, beta=1.0):
    """Student-t negative log-likelihood with KL divergence for heavy-tailed distributions.
    
    Args:
        pred_mean: Predicted mean values
        pred_log_scale: Log scale parameter (will be exponentiated)
        pred_log_df: Log degrees of freedom parameter (will be exponentiated)
        target: Target values
        kl_div: KL divergence from variational layers
        dataset_size: Size of dataset for KL scaling
        beta: KL annealing factor
    """
    from torch.distributions import StudentT
    
    # Stable parameterization with proper constraints
    pred_scale = torch.nn.functional.softplus(pred_log_scale) + 1e-4  # Ensure scale > 0
    pred_df = torch.nn.functional.softplus(pred_log_df) + 2.1  # Ensure df > 2 for finite variance
    
    # Additional clamping for numerical stability
    pred_scale = torch.clamp(pred_scale, min=1e-4, max=100.0)
    pred_df = torch.clamp(pred_df, min=2.1, max=100.0)
    
    try:
        # Create Student-t distribution
        dist = StudentT(df=pred_df, loc=pred_mean, scale=pred_scale)
        nll = -dist.log_prob(target).mean()
        
        # Check for invalid values
        if torch.isnan(nll) or torch.isinf(nll):
            # Fallback to Gaussian NLL if Student-t fails
            mse = torch.nn.functional.mse_loss(pred_mean, target)
            nll = mse
            
    except (ValueError, RuntimeError) as e:
        # Fallback to MSE if Student-t parameters are invalid
        nll = torch.nn.functional.mse_loss(pred_mean, target)
        logging.warning(f"Student-t distribution failed, using MSE fallback: {e}")
    
    # Apply KL scaling
    scaled_kl = beta * kl_div / dataset_size
    
    return nll + scaled_kl

def log_config(config, log_file='progress.json'):
    """Log training configuration to file"""
    try:
        with open(log_file, 'w') as f:
            json.dump({
                **config,
                'start_time': datetime.now().isoformat()
            }, f, indent=2)
    except Exception as e:
        logging.warning(f"Could not save config: {e}")

def smooth_kl_annealing(step, total_steps, min_beta=1e-6, max_beta=0.01, schedule_type='sigmoid'):
    """Smooth KL annealing schedule without sudden jumps.
    
    Args:
        step: Current training step
        total_steps: Total training steps
        min_beta: Minimum beta value
        max_beta: Maximum beta value  
        schedule_type: 'sigmoid', 'cosine', or 'linear'
    """
    import math
    progress = step / max(1, total_steps)
    
    if schedule_type == 'sigmoid':
        # Sigmoid annealing centered at 50% of training
        midpoint = 0.5
        steepness = 10.0  # Controls transition sharpness
        beta_factor = 1 / (1 + math.exp(-steepness * (progress - midpoint)))
    elif schedule_type == 'cosine':
        # Smooth cosine ramp from 0 to 1
        beta_factor = 0.5 * (1 - math.cos(math.pi * progress))
    else:  # linear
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