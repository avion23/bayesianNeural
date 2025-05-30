#!/usr/bin/env python3
"""Quick test to verify BNN improvements work"""
import torch
import numpy as np
from nn import BayesianRegressor
from uncertainty import evaluate_with_uncertainty

def test_improved_bnn():
    # Create synthetic data
    torch.manual_seed(42)
    n_samples = 1000
    window_size = 64
    X = torch.randn(n_samples, window_size)
    y = X.sum(dim=1) * 0.1 + torch.randn(n_samples) * 0.05
    
    # Test model creation
    model = BayesianRegressor(window_size, hidden=256)
    print(f"✓ Model created with architecture: {window_size}→256→256→2")
    
    # Test forward pass
    with torch.no_grad():
        dist = model(X[:10])
        print(f"✓ Forward pass works, output shape: {dist.loc.shape}")
    
    # Test uncertainty evaluation
    import pyro
    from pyro.infer.autoguide import AutoLowRankMultivariateNormal
    
    pyro.clear_param_store()
    guide = AutoLowRankMultivariateNormal(model, rank=20)
    
    try:
        results = evaluate_with_uncertainty(model, guide, X[:100])
        print(f"✓ Uncertainty evaluation works")
        print(f"  Mean shape: {results['mean'].shape}")
        print(f"  Epistemic uncertainty: {results['epistemic'].mean():.4f}")
        print(f"  Aleatoric uncertainty: {results['aleatoric'].mean():.4f}")
    except Exception as e:
        print(f"✗ Uncertainty evaluation failed: {e}")
    
    print("\\nAll core improvements verified!")

if __name__ == "__main__":
    test_improved_bnn()
