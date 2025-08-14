#!/usr/bin/env python3
"""
Simple training interface for Bitcoin prediction BNN.
"""
import argparse
import pandas as pd
import torch
from torch.utils.data import DataLoader
import os
import logging
from src import (BNN, SinglePassDataset, BNNTrainer, 
                 set_seed, log_config, validate_data_schema)

def parse_args():
    parser = argparse.ArgumentParser(description='Train Bitcoin Price Prediction BNN')
    parser.add_argument('--csv', required=True, help='CSV file with Bitcoin data (open, volume columns)')
    parser.add_argument('--epochs', type=int, default=30, help='Number of training epochs')
    parser.add_argument('--window', type=int, default=256, help='Window size for sequences')
    parser.add_argument('--stride', type=int, default=1, help='Stride for dataset sampling (1=all samples, >1=subsample)')
    parser.add_argument('--batch-size', type=int, default=1024, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.00348, help='Learning rate')
    parser.add_argument('--hidden', type=int, default=528, help='Hidden layer size')
    parser.add_argument('--gamma', type=float, default=0.9983, help='Gamma for delayed rewards')
    parser.add_argument('--horizon', type=int, default=1710, help='Horizon for delayed rewards')
    parser.add_argument('--device', choices=['mps'], default='mps',
                       help='Device to use (MPS only for Apple Silicon)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    parser.add_argument('--output', default='results/checkpoints/trained_bnn_model.pth', help='Output model file')
    parser.add_argument('--max-samples', type=int, help='Limit data to N samples for quick testing')
    return parser.parse_args()

def main():
    args = parse_args()
    set_seed(args.seed)
    
    # Setup logging for training progress
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    
    # Setup MPS device
    if torch.backends.mps.is_available():
        device = torch.device('mps')
        print("Using MPS acceleration on Apple Silicon")
    else:
        raise RuntimeError("MPS not available. This system requires Apple Silicon.")
    
    print(f"🚀 Training Bitcoin Prediction BNN")
    print(f"📁 Data: {args.csv}")
    print(f"⚙️  Config: {args.epochs} epochs, window={args.window}, stride={args.stride}, hidden={args.hidden}, γ={args.gamma}, horizon={args.horizon}")
    print(f"🎯 Output: {args.output}")
    print(f"🔧 Device: {device}")
    
    # Load and validate data
    print("📊 Loading data...")
    data = pd.read_csv(args.csv)
    
    if args.max_samples:
        data = data.tail(args.max_samples)
        print(f"📝 Limited to {len(data)} samples for testing")
    
    validate_data_schema(data)
    
    # Split data
    split_point = int(len(data) * 0.85)
    train_data = data.iloc[:split_point]
    val_data = data.iloc[split_point:]
    
    print(f"📈 Training samples: {len(train_data)}")
    print(f"📉 Validation samples: {len(val_data)}")
    
    # Create datasets with specified gamma and horizon
    train_dataset = SinglePassDataset(train_data, args.window, stride=args.stride, gamma=args.gamma, horizon=args.horizon)
    target_stats = (train_dataset.target_mean, train_dataset.target_std)
    input_stats = train_dataset.input_stats
    val_dataset = SinglePassDataset(val_data, args.window, stride=args.stride, gamma=args.gamma, horizon=args.horizon,
                                   target_stats=target_stats, input_stats=input_stats)
    
    print(f"🎯 Dataset sizes: train={len(train_dataset)}, val={len(val_dataset)} (stride={args.stride})")
    
    # Create data loaders
    num_workers = min(4, os.cpu_count() - 1) if os.cpu_count() > 1 else 0
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, 
                             num_workers=num_workers, persistent_workers=num_workers>0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, 
                           num_workers=num_workers, persistent_workers=num_workers>0)
    
    # Create model with optimized tanh+ELU+LayerNorm architecture
    model = BNN(window_size=args.window, 
               feature_sizes=[args.hidden * 2, args.hidden], 
               bnn_sizes=[args.hidden, 1])
    model.to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    trainer = BNNTrainer(model, optimizer, scheduler, patience=10)
    
    config = {
        'window_size': args.window,
        'hidden_size': args.hidden,
        'lr': args.lr,
        'max_epochs': args.epochs,
        'total_params': sum(p.numel() for p in model.parameters()),
        'seed': args.seed
    }
    log_config(config, 'training_progress.json')
    print(f"🧠 Model parameters: {config['total_params']:,}")
    
    # Train model
    print("🎓 Starting training...")
    trained_model = trainer.train(train_loader, val_loader, args.epochs, 
                                 None, target_stats)
    
    # Save model
    torch.save({
        'model_state_dict': trained_model.state_dict(),
        'config': config,
        'target_stats': target_stats,
        'input_stats': input_stats,
        'best_correlation': trainer.best_correlation
    }, args.output)
    
    print(f"✅ Training completed!")
    print(f"📊 Best correlation: {trainer.best_correlation:.4f}")
    print(f"💾 Model saved as: {args.output}")
    
    # Cleanup temporary files
    if os.path.exists('training_progress.json'):
        os.remove('training_progress.json')

if __name__ == "__main__":
    main()