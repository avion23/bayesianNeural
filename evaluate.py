#!/usr/bin/env python3
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from train_csv import load_market_data, fit_regressor, plot_predictions
from uncertainty import evaluate_with_uncertainty, compute_calibration_error
import argparse

def evaluate_model(csv_path, params):
    """Comprehensive model evaluation with uncertainty analysis"""
    lr, hidden, window = params
    
    # Load data
    features, targets, prices, rewards, tmean, tstd = load_market_data(csv_path, window)
    
    # Train model
    model, guide, val_indices = fit_regressor(features, targets, params, plot=False)
    
    # Evaluate on validation set
    X_val = features[val_indices]
    Y_val = targets[val_indices]
    
    # Get uncertainty estimates
    results = evaluate_with_uncertainty(model, guide, X_val, n_samples=100)
    
    # Unscale for final metrics
    pred_mean_unscaled = results['mean'] * tstd + tmean
    Y_val_unscaled = Y_val * tstd + tmean
    
    # Compute metrics
    mse = torch.nn.MSELoss()(pred_mean_unscaled, Y_val_unscaled).item()
    mae = torch.nn.L1Loss()(pred_mean_unscaled, Y_val_unscaled).item()
    nll = -torch.distributions.Normal(results['mean'], results['std']).log_prob(Y_val).mean().item()
    calibration_error = compute_calibration_error(results, Y_val)
    
    # Directional accuracy
    actual_direction = torch.sign(Y_val_unscaled)
    pred_direction = torch.sign(pred_mean_unscaled)
    directional_accuracy = (actual_direction == pred_direction).float().mean().item()
    
    metrics = {
        'mse': mse,
        'mae': mae,
        'rmse': np.sqrt(mse),
        'nll': nll,
        'calibration_error': calibration_error,
        'directional_accuracy': directional_accuracy,
        'mean_epistemic': results['epistemic'].mean().item(),
        'mean_aleatoric': results['aleatoric'].mean().item()
    }
    
    return model, guide, metrics, features, rewards, tmean, tstd, window

def compare_models():
    """Compare old vs new model configurations"""
    csv_path = 'test_data.csv'
    
    # Old configuration (from original code)
    old_params = [0.001, 128, 64]
    
    # New configuration (improved)
    new_params = [0.002, 256, 128]
    
    print("Evaluating old configuration...")
    try:
        old_model, old_guide, old_metrics, features, rewards, tmean, tstd, window = evaluate_model(csv_path, old_params)
        print("Old model metrics:")
        for k, v in old_metrics.items():
            print(f"  {k}: {v:.4f}")
    except Exception as e:
        print(f"Old model failed: {e}")
        old_metrics = None
    
    print("\\nEvaluating new configuration...")
    try:
        new_model, new_guide, new_metrics, features, rewards, tmean, tstd, window = evaluate_model(csv_path, new_params)
        print("New model metrics:")
        for k, v in new_metrics.items():
            print(f"  {k}: {v:.4f}")
    except Exception as e:
        print(f"New model failed: {e}")
        new_metrics = None
    
    # Plot comparison if both models succeeded
    if old_metrics and new_metrics:
        print("\\nImprovement summary:")
        for metric in ['mse', 'rmse', 'nll', 'calibration_error']:
            if metric in old_metrics and metric in new_metrics:
                old_val = old_metrics[metric]
                new_val = new_metrics[metric]
                improvement = (old_val - new_val) / old_val * 100
                print(f"  {metric}: {improvement:+.1f}%")
        
        # Generate plots
        plot_predictions(new_model, new_guide, features, rewards, tmean, tstd, window)

def main():
    parser = argparse.ArgumentParser(description='Evaluate BNN improvements')
    parser.add_argument('--csv', default='test_data.csv', help='Path to CSV data file')
    parser.add_argument('--lr', type=float, default=0.002, help='Learning rate')
    parser.add_argument('--hidden', type=int, default=256, help='Hidden units')
    parser.add_argument('--window', type=int, default=128, help='Window size')
    parser.add_argument('--compare', action='store_true', help='Compare old vs new')
    
    args = parser.parse_args()
    
    if args.compare:
        compare_models()
    else:
        params = [args.lr, args.hidden, args.window]
        model, guide, metrics, features, rewards, tmean, tstd, window = evaluate_model(args.csv, params)
        
        print("Model evaluation results:")
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")
        
        plot_predictions(model, guide, features, rewards, tmean, tstd, window)

if __name__ == "__main__":
    main()
