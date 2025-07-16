"""Simple model checkpointing and inference for BNN"""
import torch
import pandas as pd
import numpy as np
import pyro
from pyro.infer import Predictive
from train_single_pass import SinglePassBNN, SinglePassDataset
from pyro.infer.autoguide import AutoDiagonalNormal
import argparse
import os
from datetime import datetime

def save_simple_checkpoint(model, guide, history, suffix="final"):
    """Save only essential components"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_dir = "checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    checkpoint_path = os.path.join(checkpoint_dir, f"bnn_{timestamp}_{suffix}.pt")
    
    # Save only the guide parameters (contains learned posterior)
    guide_params = {}
    for name, param in pyro.get_param_store().items():
        if hasattr(param, 'data'):
            guide_params[name] = param.data.clone()
    
    checkpoint = {
        'guide_params': guide_params,
        'model_config': {
            'hidden_size': model.hidden_size,
            'window_size': getattr(model, 'window_size', 512),
        },
        'history': history,
        'timestamp': timestamp
    }
    
    torch.save(checkpoint, checkpoint_path, pickle_protocol=4)
    print(f"✅ Checkpoint saved: {checkpoint_path}")
    return checkpoint_path

def load_simple_checkpoint(checkpoint_path):
    """Load model from simple checkpoint"""
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    
    # Recreate model - handle both old and new formats
    config = checkpoint['model_config']
    
    # Create SinglePassBNN model
    model = SinglePassBNN(
        window_size=config.get('window_size', 512),
        hidden_size=config['hidden_size']
    )
    
    # Recreate guide
    guide = AutoDiagonalNormal(model)
    
    # Initialize guide with dummy data to create parameters
    dummy_x = torch.randn(1, 64)  # Adjust size as needed
    dummy_y = torch.randn(1)
    guide(dummy_x, dummy_y)
    
    # Load guide parameters
    for name, param in checkpoint['guide_params'].items():
        if name in pyro.get_param_store():
            pyro.get_param_store()[name].data.copy_(param)
    
    print(f"✅ Model loaded from: {checkpoint_path}")
    return model, guide, checkpoint['history']

def quick_inference(checkpoint_path, csv_path, window=64, stride=16, num_samples=50):
    """Quick inference without complex CLI"""
    print("Loading model...")
    model, guide, history = load_simple_checkpoint(checkpoint_path)
    
    print("Loading data...")
    data = pd.read_csv(csv_path)
    prices = torch.tensor(data['midprice'].values[-10000:], dtype=torch.float32)  # Last 10K points
    rewards = torch.tensor(data['reward'].values[-10000:], dtype=torch.float32)
    
    dataset = SinglePassDataset(prices, rewards, window, stride)
    print(f"Generated {len(dataset)} sequences")
    
    # Get last 20 sequences
    last_sequences = []
    last_targets = []
    
    for i in range(max(0, len(dataset) - 20), len(dataset)):
        seq, target = dataset[i]
        last_sequences.append(seq)
        last_targets.append(target)
    
    sequences_tensor = torch.stack(last_sequences)
    targets_tensor = torch.stack(last_targets)
    
    print(f"Predicting on {len(sequences_tensor)} sequences...")
    
    # Generate predictions
    model.eval()
    predictive = Predictive(model, guide=guide, num_samples=num_samples)
    
    with torch.no_grad():
        samples = predictive(sequences_tensor)
    
    obs_samples = samples['obs']
    mean_pred = obs_samples.mean(dim=0)
    std_pred = obs_samples.std(dim=0)
    
    # Show results
    print("\n" + "="*50)
    print("PREDICTIONS VS ACTUAL")
    print("="*50)
    
    for i in range(len(mean_pred)):
        pred = mean_pred[i].item()
        actual = targets_tensor[i].item()
        uncertainty = std_pred[i].item()
        error = abs(pred - actual)
        
        print(f"#{i+1:2d}: pred={pred:+6.3f}±{uncertainty:.3f} | actual={actual:+6.3f} | error={error:.3f}")
    
    mae = torch.abs(mean_pred - targets_tensor).mean().item()
    print(f"\nMean Absolute Error: {mae:.4f}")
    print("✅ Inference completed!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True, help='Checkpoint path')
    parser.add_argument('--csv', required=True, help='CSV data path')
    args = parser.parse_args()
    
    quick_inference(args.checkpoint, args.csv)