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
from pathlib import Path
from src import (BNN, SinglePassDataset, BNNTrainer, 
                 set_seed, log_config, validate_data_schema)

def parse_args():
    parser = argparse.ArgumentParser(description='Train Bitcoin Price Prediction BNN')
    parser.add_argument('--csv', required=True, help='CSV file with Bitcoin data (open, volume columns)')
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs (default: 50 for BNN convergence)')
    parser.add_argument('--window', type=int, default=256, help='Window size for sequences')
    parser.add_argument('--stride', type=int, default=1, help='Stride for dataset sampling (1=all samples, >1=subsample)')
    parser.add_argument('--batch-size', type=int, default=952, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.0018, help='Learning rate (reduced for aleatoric stability)')
    parser.add_argument('--hidden', type=int, default=280, help='Hidden layer size')
    parser.add_argument('--gamma', type=float, default=0.9984, help='Gamma for delayed rewards')
    parser.add_argument('--horizon', type=int, default=2396, help='Horizon for delayed rewards')
    parser.add_argument('--device', choices=['mps', 'cpu'], default='mps',
                       help='Device to use (default: mps)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    parser.add_argument('--output', default='results/checkpoints/trained_bnn_model.pth', help='Output model file')
    parser.add_argument('--max-samples', type=int, help='Limit data to N samples for quick testing')
    
    parser.add_argument('--patience', type=int, default=25, help='Early stopping patience (default: 25 for BNN stability)')
    parser.add_argument('--warmup-epochs', type=int, default=15, help='Epochs with minimal KL regularization (extended for stability)')
    parser.add_argument('--max-beta', type=float, help='Maximum beta for KL regularization (default: auto)')
    parser.add_argument('--beta-schedule', choices=['linear', 'cosine', 'exponential'], default='cosine', 
                       help='Beta ramp schedule (default: cosine for smooth ramp)')
    parser.add_argument('--validation-samples', type=int, default=3, help='Forward passes for validation stability')
    parser.add_argument('--use-student-t', action='store_true', help='Use Student-t likelihood for heavy-tailed distributions')
    parser.add_argument('--smooth-kl', action='store_true', help='Use smooth KL annealing without sudden ramps')
    parser.add_argument('--profile', choices=['quick', 'standard', 'thorough'], 
                       help='Training profile: quick(25 epochs), standard(50), thorough(100)')
    
    return parser.parse_args()

def main():
    args = parse_args()
    set_seed(args.seed)
    
    if args.profile:
        if args.profile == 'quick':
            args.epochs = 25
            args.warmup_epochs = 5
            args.patience = 15
        elif args.profile == 'standard':
            args.epochs = 50
            args.warmup_epochs = 15
            args.patience = 25
        elif args.profile == 'thorough':
            args.epochs = 100
            args.warmup_epochs = 20
            args.patience = 35
            args.validation_samples = 5
    
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    
    if args.device == 'mps' and torch.backends.mps.is_available():
        device = torch.device('mps')
        print("Using MPS acceleration on Apple Silicon")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    
    print(f"🚀 Training Bitcoin Prediction BNN")
    print(f"📁 Data: {args.csv}")
    print(f"⚙️  Config: {args.epochs} epochs, window={args.window}, stride={args.stride}, hidden={args.hidden}, γ={args.gamma}, horizon={args.horizon}")
    print(f"🎯 Output: {args.output}")
    print(f"🔧 Device: {device}")
    
    print("📊 Loading data...")
    data = pd.read_csv(args.csv)
    
    if args.max_samples:
        data = data.tail(args.max_samples)
        print(f"📝 Limited to {len(data)} samples for testing")
    
    validate_data_schema(data)
    
    split_point = int(len(data) * 0.85)
    train_data = data.iloc[:split_point]
    val_data = data.iloc[split_point:]
    
    print(f"📈 Training samples: {len(train_data)}")
    print(f"📉 Validation samples: {len(val_data)}")
    
    train_dataset = SinglePassDataset(train_data, args.window, stride=args.stride, gamma=args.gamma, horizon=args.horizon)
    target_stats = (train_dataset.target_mean, train_dataset.target_std)
    input_stats = train_dataset.input_stats
    val_dataset = SinglePassDataset(val_data, args.window, stride=args.stride, gamma=args.gamma, horizon=args.horizon,
                                   target_stats=target_stats, input_stats=input_stats)
    
    print(f"🎯 Dataset sizes: train={len(train_dataset)}, val={len(val_dataset)} (stride={args.stride})")
    
    cpu_count = os.cpu_count() or 1
    num_workers = min(4, max(1, cpu_count) - 1) if cpu_count > 1 else 0
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, 
                             num_workers=num_workers, persistent_workers=num_workers>0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, 
                           num_workers=num_workers, persistent_workers=num_workers>0)
    
    if args.use_student_t:
        model = BNN(window_size=args.window, 
                   feature_sizes=[args.hidden * 2, args.hidden], 
                   bnn_sizes=[args.hidden, 3],
                   use_student_t=True)
        print(f"📈 Using Student-t likelihood for heavy-tailed distributions")
    else:
        model = BNN(window_size=args.window, 
                   feature_sizes=[args.hidden * 2, args.hidden], 
                   bnn_sizes=[args.hidden, 2],
                   predict_variance=True)
        print(f"📊 Using Gaussian likelihood with aleatoric uncertainty")
    model.to(device)
    
    variance_params = []
    mean_params = []
    
    for name, param in model.named_parameters():
        if 'bias_logvar' in name or 'weight_logvar' in name:
            variance_params.append(param)
        else:
            mean_params.append(param)
    
    optimizer = torch.optim.Adam([
        {'params': mean_params, 'lr': args.lr},
        {'params': variance_params, 'lr': args.lr * 0.05}
    ], weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    trainer = BNNTrainer(model, optimizer, scheduler, 
                        patience=args.patience,
                        warmup_epochs=args.warmup_epochs,
                        max_beta=args.max_beta,
                        beta_schedule=args.beta_schedule,
                        validation_samples=args.validation_samples,
                        use_student_t=args.use_student_t,
                        use_smooth_schedule=args.smooth_kl)
    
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
    
    print("🎓 Starting training...")
    trained_model = trainer.train(train_loader, val_loader, args.epochs, 
                                 None, target_stats)
    
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    
    torch.save({
        'model_state_dict': trained_model.state_dict(),
        'window_size': args.window,
        'feature_sizes': [args.hidden * 2, args.hidden],
        'bnn_sizes': [args.hidden, 3 if args.use_student_t else 2],
        'use_student_t': args.use_student_t,
        'use_smooth_kl': args.smooth_kl,
        'gamma': args.gamma,
        'horizon': args.horizon,
        'config': config,
        'target_stats': target_stats,
        'input_stats': input_stats,
        'best_correlation': trainer.best_correlation,
        'correlation_history': trainer.correlation_history,
        'beta_history': trainer.beta_history
    }, args.output)
    
    print(f"✅ Training completed!")
    print(f"📊 Best correlation: {trainer.best_correlation:.4f}")
    print(f"💾 Model saved as: {args.output}")
    
    if os.path.exists('training_progress.json'):
        os.remove('training_progress.json')

if __name__ == "__main__":
    main()