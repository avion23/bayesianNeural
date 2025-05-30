import torch
import pyro
from pyro.infer import Predictive

def evaluate_with_uncertainty(model, guide, features, n_samples=100):
    """Get proper predictive uncertainty from BNN"""
    model.eval()
    guide.eval()
    
    predictive = Predictive(model, guide=guide, 
                          num_samples=n_samples,
                          return_sites=["obs"])
    
    with torch.no_grad():
        samples = predictive(features)
        
    predictions = samples["obs"]
    
    # Epistemic uncertainty (model uncertainty)
    epistemic = predictions.var(dim=0)
    
    # Aleatoric uncertainty (data noise) - from model's scale
    dist = model(features)
    aleatoric = dist.scale.mean(0)
    
    # Total predictive uncertainty
    total_uncertainty = epistemic + aleatoric**2
    
    return {
        'mean': predictions.mean(0),
        'std': total_uncertainty.sqrt(),
        'epistemic': epistemic.sqrt(),
        'aleatoric': aleatoric
    }

def compute_calibration_error(results, targets, n_bins=10):
    """Compute reliability diagram and ECE"""
    confidences = 1.0 / (1.0 + results['std'])
    errors = torch.abs(results['mean'] - targets)
    
    bin_boundaries = torch.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    ece = 0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = in_bin.float().mean()
        
        if prop_in_bin > 0:
            accuracy_in_bin = (errors[in_bin] < results['std'][in_bin]).float().mean()
            avg_confidence_in_bin = confidences[in_bin].mean()
            ece += torch.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
            
    return ece.item()
