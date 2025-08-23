import torch
import random
import numpy as np
import json
import logging
from datetime import datetime

def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

def setup_mps_device():
    if torch.backends.mps.is_available():
        device = torch.device('mps')
        print("MPS enabled")
        return device
    else:
        raise RuntimeError("MPS not available. This system requires Apple Silicon.")

def add_kl_term(loss, kl_div, dataset_size, beta):
    return loss + beta * kl_div / dataset_size

def compute_loss(outputs, target, vol_target=None, likelihood="gaussian", dataset_size=1, beta=1.0, vol_weight=0.2):
    kl_div = outputs["kl"]
    pred_mean = outputs["mean"]
    
    if likelihood == "mse":
        main_loss = torch.nn.functional.mse_loss(pred_mean, target, reduction='mean')
    elif likelihood == "gaussian":
        pred_log_var = torch.clamp(outputs["log_var"], -5, 5)
        pred_var = torch.clamp(torch.exp(pred_log_var), min=1e-4, max=100.0)
        main_loss = 0.5 * (torch.log(pred_var) + (target - pred_mean)**2 / pred_var).mean()
    elif likelihood == "student-t":
        pred_scale = torch.clamp(torch.nn.functional.softplus(outputs["log_scale"]) + 1e-4, min=1e-4, max=100.0).float()
        pred_df = torch.clamp(torch.nn.functional.softplus(outputs["log_df"]) + 2.1, min=2.1, max=100.0).float()
        diff = (target - pred_mean).float()
        pi_tensor = torch.tensor(torch.pi, dtype=torch.float32, device=pred_df.device)
        log_norm = (torch.lgamma((pred_df + 1) / 2).float() - torch.lgamma(pred_df / 2).float() - 
                   0.5 * torch.log(pi_tensor * pred_df) - torch.log(pred_scale))
        nll = (-log_norm + 0.5 * (pred_df + 1) * torch.log1p(diff**2 / (pred_df * pred_scale**2))).float()
        main_loss = nll.mean()
        if torch.isnan(main_loss) or torch.isinf(main_loss):
            main_loss = torch.nn.functional.mse_loss(pred_mean, target)
    else:
        raise ValueError(f"Unknown likelihood: {likelihood}")
    
    total_loss = add_kl_term(main_loss, kl_div, dataset_size, beta)
    
    if "volatility" in outputs and vol_target is not None:
        vol_loss = torch.nn.functional.mse_loss(outputs["volatility"], vol_target)
        total_loss += vol_weight * vol_loss
        return total_loss, vol_loss
    
    return total_loss, 0.0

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
                  warmup_ratio=0.5, min_beta=1e-6, max_beta=None, smooth=False, grokking_mode=False):
    if max_beta is None:
        if by == "step":
            max_beta = min(0.01 if smooth else 0.1, (20000.0 if smooth else 50000.0) / dataset_size)
        else:
            max_beta = min(1.0, 100000.0 / dataset_size)
    
    if grokking_mode:
        warmup_ratio = min(0.3, warmup_ratio)
        max_beta = max_beta * 0.5
        
    warmup_threshold = int(total_steps_or_epochs * warmup_ratio) if by == "step" else max(1, int(total_steps_or_epochs * warmup_ratio))
    
    if step_or_epoch < warmup_threshold:
        return 0.001 if by == "step" else 0.01
    
    if grokking_mode:
        phase1_end = int(total_steps_or_epochs * 0.6)
        phase2_end = int(total_steps_or_epochs * 0.85)
        
        if step_or_epoch < phase1_end:
            progress = (step_or_epoch - warmup_threshold) / max(1, phase1_end - warmup_threshold)
            progress = min(1.0, progress)
        elif step_or_epoch < phase2_end:
            progress = 0.8 + 0.1 * (step_or_epoch - phase1_end) / max(1, phase2_end - phase1_end)
        else:
            progress = 0.9 + 0.1 * (step_or_epoch - phase2_end) / max(1, total_steps_or_epochs - phase2_end)
    else:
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
                pred_scale = torch.clamp(torch.nn.functional.softplus(outputs["log_scale"]) + 1e-4, min=1e-4, max=2.0)
                pred_df = torch.clamp(torch.nn.functional.softplus(outputs["log_df"]) + 3.0, min=3.0, max=30.0)
                aleatoric_var = torch.where(pred_df > 2, pred_scale**2 * pred_df / (pred_df - 2), pred_scale**2 * 2.0)
            elif model.likelihood == "gaussian":
                aleatoric_var = torch.exp(torch.clamp(outputs["log_var"], -5, 5))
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

def crps_gaussian(predictions, targets, variances):
    import torch, math
    std = torch.sqrt(variances + 1e-8)
    normalized = (targets - predictions) / std
    crps = std * (normalized * (2 * torch.distributions.Normal(0, 1).cdf(normalized) - 1) + 
                  2 * torch.distributions.Normal(0, 1).log_prob(normalized).exp() - 1 / math.sqrt(math.pi))
    return crps.mean().item()

def nlpd_gaussian(predictions, targets, variances):
    import torch, math
    log_prob = -0.5 * (torch.log(2 * math.pi * variances + 1e-8) + (targets - predictions)**2 / (variances + 1e-8))
    return -log_prob.mean().item()

def coverage_probability(predictions, targets, intervals_lower, intervals_upper):
    return torch.logical_and(targets >= intervals_lower, targets <= intervals_upper).float().mean().item()

def pit_values(predictions, targets, variances):
    import torch
    std = torch.sqrt(variances + 1e-8)
    normalized = (targets - predictions) / std
    return torch.distributions.Normal(0, 1).cdf(normalized).cpu().numpy()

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
        except:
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
    
    if include_uncertainty and predictions_dict:
        uncertainty_metrics = compute_uncertainty_metrics(predictions_dict, targets, target_stats)
        result.update(uncertainty_metrics)
    
    return result

def compute_uncertainty_metrics(predictions_dict, targets, target_stats=None):
    import torch, numpy as np
    
    if isinstance(predictions_dict['mean'], np.ndarray):
        predictions_dict = {k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in predictions_dict.items()}
    if isinstance(targets, np.ndarray): targets = torch.from_numpy(targets)
    
    device = predictions_dict['mean'].device
    targets = targets.to(device)
    mean_pred = predictions_dict['mean']
    total_var = predictions_dict['total_var']
    
    if target_stats:
        target_mean, target_std = target_stats
        if hasattr(target_mean, 'item'): target_mean, target_std = target_mean.item(), target_std.item()
        mean_pred = mean_pred * target_std + target_mean
        targets = targets * target_std + target_mean
        total_var = total_var * (target_std ** 2)
    
    mae = torch.mean(torch.abs(targets - mean_pred)).item()
    mse = torch.mean((targets - mean_pred) ** 2).item()
    rmse = np.sqrt(mse)
    
    if torch.std(targets) > 1e-8 and torch.std(mean_pred) > 1e-8:
        correlation = np.corrcoef(mean_pred.cpu().numpy(), targets.cpu().numpy())[0,1]
        correlation = 0.0 if np.isnan(correlation) else correlation
    else:
        correlation = 0.0
    
    crps = crps_gaussian(mean_pred, targets, total_var)
    nlpd = nlpd_gaussian(mean_pred, targets, total_var)
    
    if target_stats:
        intervals_95_lower = predictions_dict['pred_interval_95']['lower'] * target_std + target_mean
        intervals_95_upper = predictions_dict['pred_interval_95']['upper'] * target_std + target_mean
        intervals_80_lower = predictions_dict['pred_interval_80']['lower'] * target_std + target_mean
        intervals_80_upper = predictions_dict['pred_interval_80']['upper'] * target_std + target_mean
    else:
        intervals_95_lower = predictions_dict['pred_interval_95']['lower']
        intervals_95_upper = predictions_dict['pred_interval_95']['upper'] 
        intervals_80_lower = predictions_dict['pred_interval_80']['lower']
        intervals_80_upper = predictions_dict['pred_interval_80']['upper']
    
    coverage_95 = coverage_probability(mean_pred, targets, intervals_95_lower, intervals_95_upper)
    coverage_80 = coverage_probability(mean_pred, targets, intervals_80_lower, intervals_80_upper)
    pit = pit_values(mean_pred, targets, total_var)
    
    epistemic_var = predictions_dict['epistemic_var']
    aleatoric_var = predictions_dict['aleatoric_var']
    
    if target_stats:
        epistemic_var = epistemic_var * (target_std ** 2)
        aleatoric_var = aleatoric_var * (target_std ** 2)
    
    epistemic_frac = (epistemic_var / (total_var + 1e-8)).mean().item()
    aleatoric_frac = (aleatoric_var / (total_var + 1e-8)).mean().item()
    
    return {
        'mae': mae, 'mse': mse, 'rmse': rmse, 'correlation': correlation,
        'crps': crps, 'nlpd': nlpd, 'coverage_95': coverage_95, 'coverage_80': coverage_80, 'pit_values': pit,
        'epistemic_fraction': epistemic_frac, 'aleatoric_fraction': aleatoric_frac,
        'total_uncertainty': torch.mean(torch.sqrt(total_var + 1e-8)).item(),
        'epistemic_uncertainty': torch.mean(torch.sqrt(epistemic_var + 1e-8)).item(),
        'aleatoric_uncertainty': torch.mean(torch.sqrt(aleatoric_var + 1e-8)).item()
    }