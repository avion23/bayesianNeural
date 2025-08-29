import torch

import numpy as np
import json
import logging
from datetime import datetime

PI = torch.pi

def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)

def setup_mps_device():
    if torch.backends.mps.is_available():
        device = torch.device('mps')
        return device
    else:
        raise RuntimeError("MPS not available. This system requires Apple Silicon.")

def add_kl_term(loss, kl_div, dataset_size, beta):
    return loss + beta * kl_div / dataset_size

def compute_loss(outputs, target, vol_target=None, likelihood="gaussian", **kwargs):
    pred_mean = outputs["mean"]
    kl_div = outputs["kl"]

    if likelihood == "mse":
        main_loss = torch.nn.functional.mse_loss(pred_mean, target)
    elif likelihood == "gaussian":
        log_var = outputs["log_var"]
        var = log_var.exp().clamp_min(1e-6)
        main_loss = 0.5 * (log_var + (target - pred_mean).pow(2) / var).mean()
    elif likelihood == "student-t":
        log_scale = outputs["log_scale"]
        log_df = outputs["log_df"]
        
        scale = torch.nn.functional.softplus(log_scale) + 1e-4
        df = torch.nn.functional.softplus(log_df) + 2.1
        
        diff_sq = (target - pred_mean).pow(2)
        scale_sq = scale.pow(2)
        
        log_normalizer = (
            torch.lgamma(0.5 * (df + 1)) - torch.lgamma(0.5 * df) - 
            0.5 * torch.log(df * PI) - torch.log(scale)
        )
        
        ratio = diff_sq / (df * scale_sq + 1e-8)
        log_likelihood = log_normalizer - 0.5 * (df + 1) * torch.log1p(ratio)
        
        main_loss = -log_likelihood.mean()
        
        if torch.isnan(main_loss) or torch.isinf(main_loss):
            main_loss = torch.nn.functional.mse_loss(pred_mean, target)
    else:
        raise ValueError(f"Unknown likelihood: {likelihood}")

    vol_loss = torch.tensor(0.0, device=pred_mean.device)
    if vol_target is not None and "volatility" in outputs:
        vol_loss = torch.nn.functional.mse_loss(outputs["volatility"], vol_target)

    return main_loss, vol_loss, kl_div

def log_config(config, log_file='progress.json'):
    try:
        with open(log_file, 'w') as f:
            json.dump({
                **config,
                'start_time': datetime.now().isoformat()
            }, f, indent=2)
    except Exception as e:
        logging.warning(f"Could not save config: {e}")

def beta_schedule(step_or_epoch, total_steps_or_epochs, dataset_size, by="step", schedule_type="linear", 
                  warmup_ratio=0.5, min_beta=1e-6, max_beta=None, smooth=False):
    if max_beta is None:
        if by == "step":
            max_beta = min(0.01 if smooth else 0.1, (20000.0 if smooth else 50000.0) / dataset_size)
        else:
            max_beta = min(1.0, 100000.0 / dataset_size)
    
    warmup_threshold = int(total_steps_or_epochs * warmup_ratio) if by == "step" else max(1, int(total_steps_or_epochs * warmup_ratio))
    
    if step_or_epoch < warmup_threshold:
        return 0.001 if by == "step" else 0.01
    
    progress = (step_or_epoch - warmup_threshold) / max(1, total_steps_or_epochs - warmup_threshold)
    progress = min(1.0, progress)
    
    if smooth and schedule_type == "sigmoid":
        import math
        beta_factor = 1 / (1 + math.exp(-10.0 * (progress - 0.5)))
    elif schedule_type == "cosine":
        beta_factor = 0.5 * (1 - np.cos(np.pi * progress * (0.8 if by == "step" else 1.0)))
    elif schedule_type == "exponential":
        beta_factor = progress ** (3 if by == "step" else 2)
    else:
        beta_factor = progress
    
    base_beta = 0.001 if by == "step" else 0.01
    return min(max_beta, base_beta + (max_beta - base_beta) * beta_factor)

def sample_predictions(model, x_price, x_volume, n_samples=10, return_samples=False):
    model.eval()
    samples, aleatoric_vars = [], []
    
    with torch.no_grad():
        for _ in range(n_samples):
            outputs = model(x_price, x_volume, sample=True)
            pred_mean = outputs["mean"]
            
            if model.likelihood == "student-t":
                pred_scale = torch.nn.functional.softplus(outputs["log_scale"]) + 1e-4
                pred_df = torch.nn.functional.softplus(outputs["log_df"]) + 2.1
                aleatoric_var = torch.where(
                    pred_df > 2, 
                    pred_scale.pow(2) * pred_df / (pred_df - 2), 
                    pred_scale.pow(2) * 2.0
                )
            elif model.likelihood == "gaussian":
                aleatoric_var = outputs["log_var"].exp().clamp_min(1e-8)
            else:
                aleatoric_var = torch.zeros_like(pred_mean)
                
            samples.append(pred_mean)
            aleatoric_vars.append(aleatoric_var)
    
    samples = torch.stack(samples)
    aleatoric_vars = torch.stack(aleatoric_vars)
    
    mean_pred = samples.mean(dim=0)
    epistemic_var = samples.var(dim=0, unbiased=True)
    aleatoric_var = aleatoric_vars.mean(dim=0)
    total_var = epistemic_var + aleatoric_var
    total_std = torch.sqrt(total_var + 1e-8)
    
    result = {
        'mean': mean_pred,
        'epistemic_var': epistemic_var,
        'aleatoric_var': aleatoric_var,
        'total_var': total_var,
        'total_std': total_std,
        'pred_interval_95': {'lower': mean_pred - 1.96 * total_std, 'upper': mean_pred + 1.96 * total_std},
        'pred_interval_80': {'lower': mean_pred - 1.28 * total_std, 'upper': mean_pred + 1.28 * total_std}
    }
    
    if return_samples: 
        result['samples'] = samples
    return result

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





def compute_metrics(predictions, targets, target_stats=None, include_uncertainty=False, predictions_dict=None):
    if isinstance(predictions, np.ndarray):
        predictions = torch.from_numpy(predictions)
    if isinstance(targets, np.ndarray):
        targets = torch.from_numpy(targets)
    
    device = predictions.device if hasattr(predictions, 'device') else torch.device('cpu')
    predictions = predictions.to(device)
    targets = targets.to(device)
    
    if target_stats:
        target_mean, target_std = target_stats
        if hasattr(target_mean, 'item'):
            target_mean, target_std = target_mean.item(), target_std.item()
        predictions = predictions * target_std + target_mean
        targets = targets * target_std + target_mean
    
    if torch.std(targets) > 1e-8 and torch.std(predictions) > 1e-8:
        p_np, t_np = predictions.cpu().numpy(), targets.cpu().numpy()
        try:
            correlation = np.corrcoef(p_np, t_np)[0,1]
            correlation = 0.0 if np.isnan(correlation) else correlation
        except Exception as e:
            logging.warning(f"Correlation computation failed: {e}")
            correlation = 0.0
        correlation_p = 0.0
    else:
        correlation, correlation_p = 0.0, 1.0
        
    mae = torch.mean(torch.abs(targets - predictions)).item()
    mse = torch.mean((targets - predictions) ** 2).item()
    rmse = np.sqrt(mse)
    
    result = {
        'loss': mse,
        'mse': mse,
        'rmse': rmse,
        'correlation': correlation,
        'correlation_p': correlation_p,
        'mae': mae
    }
    
    
    return result

