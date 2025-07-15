"""Inference with saved BNN model"""
import torch
import pandas as pd
import numpy as np
import pyro
from pyro.infer import Predictive
from train_scalable import ScalableTemporalBNN, load_model_checkpoint, TemporalSequenceDataset
import argparse
import glob
import os

def predict_with_uncertainty(model, guide, sequences, num_samples=100):
    """Generate predictions with Bayesian uncertainty"""
    model.eval()
    
    predictive = Predictive(model, guide=guide, num_samples=num_samples)
    
    with torch.no_grad():
        samples = predictive(sequences)
        
    # Extract predictions
    obs_samples = samples['obs']  # Shape: (num_samples, batch_size)
    
    # Calculate statistics
    mean_pred = obs_samples.mean(dim=0)
    std_pred = obs_samples.std(dim=0)
    
    # Confidence intervals
    lower_95 = torch.quantile(obs_samples, 0.025, dim=0)
    upper_95 = torch.quantile(obs_samples, 0.975, dim=0)
    lower_68 = torch.quantile(obs_samples, 0.16, dim=0)
    upper_68 = torch.quantile(obs_samples, 0.84, dim=0)
    
    return {
        'mean': mean_pred,
        'std': std_pred,
        'ci_95_lower': lower_95,
        'ci_95_upper': upper_95,
        'ci_68_lower': lower_68,
        'ci_68_upper': upper_68,
        'samples': obs_samples
    }

def run_inference():
    """Main inference pipeline"""
    parser = argparse.ArgumentParser(description='BNN Inference')
    parser.add_argument('--checkpoint', help='Path to checkpoint file')
    parser.add_argument('--csv', required=True, help='Path to CSV data file')
    parser.add_argument('--window', type=int, default=128, help='Window size')
    parser.add_argument('--stride', type=int, default=8, help='Stride for sequences')
    parser.add_argument('--samples', type=int, default=100, help='Number of posterior samples')
    parser.add_argument('--last_n', type=int, default=50, help='Predict on last N sequences')
    
    args = parser.parse_args()
    
    # Find latest checkpoint if not specified
    if args.checkpoint is None:
        checkpoint_files = glob.glob("checkpoints/temporal_bnn_*_final.pt")
        if not checkpoint_files:
            print("❌ No checkpoints found. Train a model first.")
            return
        args.checkpoint = max(checkpoint_files, key=os.path.getctime)
        print(f"🔍 Using latest checkpoint: {args.checkpoint}")
    
    # Load model
    print("📂 Loading model...")
    model, guide, history = load_model_checkpoint(args.checkpoint)
    
    # Load data
    print("📊 Loading data...")
    data = pd.read_csv(args.csv)
    prices = torch.tensor(data['midprice'].values, dtype=torch.float32)
    rewards = torch.tensor(data['reward'].values, dtype=torch.float32)
    
    # Create dataset
    dataset = TemporalSequenceDataset(prices, rewards, args.window, args.stride)
    print(f"📈 Generated {len(dataset)} sequences")
    
    # Get last N sequences for prediction
    last_sequences = []
    last_targets = []
    
    start_idx = max(0, len(dataset) - args.last_n)
    for i in range(start_idx, len(dataset)):
        seq, target = dataset[i]
        last_sequences.append(seq)
        last_targets.append(target)
    
    sequences_tensor = torch.stack(last_sequences)
    targets_tensor = torch.stack(last_targets)
    
    print(f"🎯 Predicting on last {len(sequences_tensor)} sequences...")
    
    # Generate predictions with uncertainty
    predictions = predict_with_uncertainty(model, guide, sequences_tensor, args.samples)
    
    # Display results
    print("\n" + "="*60)
    print("BAYESIAN PREDICTIONS WITH UNCERTAINTY")
    print("="*60)
    
    for i in range(min(10, len(predictions['mean']))):  # Show first 10
        mean = predictions['mean'][i].item()
        std = predictions['std'][i].item()
        actual = targets_tensor[i].item()
        ci_95_low = predictions['ci_95_lower'][i].item()
        ci_95_high = predictions['ci_95_upper'][i].item()
        
        error = abs(mean - actual)
        within_95 = ci_95_low <= actual <= ci_95_high
        
        print(f"Sample {i+1:2d}: "
              f"pred={mean:+6.3f}±{std:.3f} | "
              f"actual={actual:+6.3f} | "
              f"error={error:.3f} | "
              f"95%CI=[{ci_95_low:+6.3f}, {ci_95_high:+6.3f}] "
              f"{'✅' if within_95 else '❌'}")
    
    # Overall statistics
    mean_error = torch.abs(predictions['mean'] - targets_tensor).mean().item()
    rmse = torch.sqrt(torch.pow(predictions['mean'] - targets_tensor, 2).mean()).item()
    
    # Coverage analysis
    within_95 = ((predictions['ci_95_lower'] <= targets_tensor) & 
                  (targets_tensor <= predictions['ci_95_upper'])).float().mean().item()
    within_68 = ((predictions['ci_68_lower'] <= targets_tensor) & 
                  (targets_tensor <= predictions['ci_68_upper'])).float().mean().item()
    
    print(f"\n📊 PERFORMANCE METRICS:")
    print(f"   Mean Absolute Error: {mean_error:.4f}")
    print(f"   RMSE: {rmse:.4f}")
    print(f"   95% Coverage: {within_95:.1%} (target: 95%)")
    print(f"   68% Coverage: {within_68:.1%} (target: 68%)")
    
    # Uncertainty quality assessment
    if within_95 >= 0.90:
        print("✅ EXCELLENT: Well-calibrated uncertainty estimates")
    elif within_95 >= 0.80:
        print("✅ GOOD: Reasonable uncertainty calibration")
    else:
        print("⚠️  CAUTION: Uncertainty may be underestimated")
    
    return predictions, targets_tensor

if __name__ == "__main__":
    run_inference()