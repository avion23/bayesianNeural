"""
Simple uncertainty evaluation - just the basics
No complex metrics, just MSE, standard deviation, and basic uncertainty
"""
import torch
from pyro.infer import Predictive

def evaluate_with_uncertainty(model, guide, features, n_samples=100):
    """Simple uncertainty evaluation"""
    model.eval()
    guide.eval()
    
    predictive = Predictive(model, guide=guide, num_samples=n_samples)
    
    with torch.no_grad():
        samples = predictive(features)
    
    predictions = samples["obs"]  # (n_samples, n_points)
    
    # Basic statistics
    mean_pred = predictions.mean(0)
    std_pred = predictions.std(0)
    
    # Get model's inherent uncertainty
    with torch.no_grad():
        dist = model(features)
        model_uncertainty = dist.scale.mean(0)
    
    return {
        'mean': mean_pred,
        'std': std_pred,
        'model_uncertainty': model_uncertainty,
        'samples': predictions
    }

def simple_metrics(predictions, targets):
    """Basic evaluation metrics"""
    mse = torch.nn.MSELoss()(predictions['mean'], targets).item()
    mae = torch.nn.L1Loss()(predictions['mean'], targets).item()
    
    # Directional accuracy
    pred_direction = torch.sign(predictions['mean'])
    target_direction = torch.sign(targets)
    directional_acc = (pred_direction == target_direction).float().mean().item()
    
    return {
        'mse': mse,
        'mae': mae,
        'directional_accuracy': directional_acc,
        'mean_uncertainty': predictions['std'].mean().item()
    }