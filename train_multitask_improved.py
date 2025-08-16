#!/usr/bin/env python3
import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
import time
import os
from src.models import BNN
from src.datasets import SinglePassDataset
from src.trainer import batch_train_step
from src.multitask_loss import MultiTaskLossWrapper
from src.utils import smooth_kl_annealing
import matplotlib.pyplot as plt

def train_improved_multitask():
    print("🚀 Training Improved Multi-Task BNN")
    print("=" * 50)
    
    config = {
        'window_size': 256,
        'batch_size': 128,
        'learning_rate': 0.001,
        'epochs': 30,
        'gamma': 0.997,
        'horizon': 1710,
        'device': 'mps' if torch.backends.mps.is_available() else 'cpu'
    }
    
    print(f"Configuration: {config}")
    print(f"Key improvement: gamma={config['gamma']:.3f} (was 0.9983)")
    
    print("\n📊 Loading data...")
    data = pd.read_csv('btc_training_fixed.csv').iloc[-100000:].reset_index(drop=True)
    print(f"Using {len(data)} samples")
    
    train_size = int(0.8 * len(data))
    train_data = data.iloc[:train_size]
    val_data = data.iloc[train_size:]
    
    print(f"Train: {len(train_data)}, Val: {len(val_data)}")
    
    print("\n🔧 Creating datasets...")
    train_dataset = SinglePassDataset(
        train_data, config['window_size'], stride=10,
        gamma=config['gamma'], horizon=config['horizon']
    )
    
    val_dataset = SinglePassDataset(
        val_data, config['window_size'], stride=50,
        gamma=config['gamma'], horizon=config['horizon'],
        input_stats=train_dataset.input_stats,
        target_stats=(train_dataset.target_mean, train_dataset.target_std),
        preprocessor=train_dataset.preprocessor
    )
    
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False)
    
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    
    print("\n🧠 Creating model...")
    model = BNN(
        window_size=config['window_size'],
        feature_sizes=[512, 256],
        bnn_sizes=[256, 3],
        use_student_t=True,
        predict_volatility=True,
        prior_std=0.5
    )
    
    model = model.to(config['device'])
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    multitask_wrapper = MultiTaskLossWrapper().to(config['device'])
    
    all_params = list(model.parameters()) + list(multitask_wrapper.parameters())
    optimizer = torch.optim.Adam(all_params, lr=config['learning_rate'])
    
    history = {
        'train_loss': [],
        'train_vol_loss': [],
        'val_loss': [],
        'val_vol_loss': [],
        'main_correlation': [],
        'vol_correlation': [],
        'main_precision': [],
        'vol_precision': []
    }
    
    best_val_loss = float('inf')
    best_main_corr = -float('inf')
    
    print("\n🎯 Starting training...")
    for epoch in range(config['epochs']):
        start_time = time.time()
        
        model.train()
        multitask_wrapper.train()
        train_losses = []
        train_vol_losses = []
        main_precisions = []
        vol_precisions = []
        beta = smooth_kl_annealing(epoch, config['epochs'], max_beta=0.1)
        
        for batch_idx, (x_price, x_volume, target, vol_target) in enumerate(train_loader):
            loss, vol_loss, main_prec, vol_prec = batch_train_step(
                model, optimizer, x_price, x_volume, target, vol_target,
                dataset_size=len(train_dataset), beta=beta,
                use_student_t=True, multitask_wrapper=multitask_wrapper
            )
            train_losses.append(loss)
            train_vol_losses.append(vol_loss)
            main_precisions.append(main_prec)
            vol_precisions.append(vol_prec)
            
            if batch_idx % 30 == 0:
                print(f"  Batch {batch_idx}: Loss={loss:.4f}, Vol={vol_loss:.4f}, MainPrec={main_prec:.3f}, VolPrec={vol_prec:.3f}")
        
        model.eval()
        multitask_wrapper.eval()
        val_losses = []
        val_vol_losses = []
        main_predictions = []
        main_actuals = []
        vol_predictions = []
        vol_actuals = []
        
        with torch.no_grad():
            for x_price, x_volume, target, vol_target in val_loader:
                x_price = x_price.to(config['device'])
                x_volume = x_volume.to(config['device'])
                target = target.to(config['device'])
                vol_target = vol_target.to(config['device'])
                
                outputs = model(x_price, x_volume)
                pred_mean, pred_log_scale, pred_log_df, vol_pred, kl_div = outputs
                
                pred_log_df = torch.clamp(pred_log_df, min=-2, max=5)
                
                from src.utils import student_t_nll_loss
                main_loss = student_t_nll_loss(pred_mean, pred_log_scale, pred_log_df, target, kl_div, len(val_dataset), beta)
                vol_loss = torch.nn.functional.mse_loss(vol_pred, vol_target)
                
                total_loss, _, _ = multitask_wrapper(main_loss, vol_loss)
                
                val_losses.append(total_loss.item())
                val_vol_losses.append(vol_loss.item())
                
                main_predictions.extend(pred_mean.cpu().numpy())
                main_actuals.extend(target.cpu().numpy())
                vol_predictions.extend(vol_pred.cpu().numpy())
                vol_actuals.extend(vol_target.cpu().numpy())
        
        main_corr = np.corrcoef(main_predictions, main_actuals)[0, 1] if len(main_predictions) > 10 else 0.0
        vol_corr = np.corrcoef(vol_predictions, vol_actuals)[0, 1] if len(vol_predictions) > 10 else 0.0
        if np.isnan(main_corr): main_corr = 0.0
        if np.isnan(vol_corr): vol_corr = 0.0
        
        avg_train_loss = np.mean(train_losses)
        avg_train_vol_loss = np.mean(train_vol_losses)
        avg_val_loss = np.mean(val_losses)
        avg_val_vol_loss = np.mean(val_vol_losses)
        avg_main_prec = np.mean(main_precisions)
        avg_vol_prec = np.mean(vol_precisions)
        
        history['train_loss'].append(avg_train_loss)
        history['train_vol_loss'].append(avg_train_vol_loss)
        history['val_loss'].append(avg_val_loss)
        history['val_vol_loss'].append(avg_val_vol_loss)
        history['main_correlation'].append(main_corr)
        history['vol_correlation'].append(vol_corr)
        history['main_precision'].append(avg_main_prec)
        history['vol_precision'].append(avg_vol_prec)
        
        epoch_time = time.time() - start_time
        
        print(f"Epoch {epoch+1}/{config['epochs']} ({epoch_time:.1f}s)")
        print(f"  Train: Loss={avg_train_loss:.4f}, Vol={avg_train_vol_loss:.4f}")
        print(f"  Val:   Loss={avg_val_loss:.4f}, Vol={avg_val_vol_loss:.4f}")
        print(f"  Corr:  Main={main_corr:.4f}, Vol={vol_corr:.4f}")
        print(f"  Prec:  Main={avg_main_prec:.3f}, Vol={avg_vol_prec:.3f}, Beta={beta:.4f}")
        
        if main_corr > best_main_corr:
            best_main_corr = main_corr
            print(f"  💾 New best main correlation! Saving...")
            
            os.makedirs('results/checkpoints', exist_ok=True)
            torch.save({
                'model_state_dict': model.state_dict(),
                'multitask_wrapper_state_dict': multitask_wrapper.state_dict(),
                'window_size': config['window_size'],
                'feature_sizes': [512, 256],
                'bnn_sizes': [256, 3],
                'use_student_t': True,
                'predict_volatility': True,
                'gamma': config['gamma'],
                'horizon': config['horizon'],
                'input_stats': train_dataset.input_stats,
                'target_stats': (train_dataset.target_mean, train_dataset.target_std),
                'volatility_stats': train_dataset.vol_stats,
                'best_main_correlation': main_corr,
                'best_vol_correlation': vol_corr,
                'epoch': epoch,
                'config': config
            }, 'results/checkpoints/improved_multitask_bnn_model.pth')
        
        print()
    
    print("🎉 Training completed!")
    
    print("\n📈 Plotting training history...")
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    epochs_range = range(1, len(history['train_loss']) + 1)
    
    ax1.plot(epochs_range, history['train_loss'], 'b-', label='Train Total')
    ax1.plot(epochs_range, history['val_loss'], 'r-', label='Val Total')
    ax1.set_title('Total Loss (with Uncertainty Weighting)')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    ax2.plot(epochs_range, history['main_correlation'], 'g-', label='Main Task')
    ax2.plot(epochs_range, history['vol_correlation'], 'orange', label='Vol Task')
    ax2.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    ax2.set_title('Validation Correlations')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Correlation')
    ax2.legend()
    ax2.grid(True)
    
    ax3.plot(epochs_range, history['main_precision'], 'b-', label='Main Precision')
    ax3.plot(epochs_range, history['vol_precision'], 'r-', label='Vol Precision')
    ax3.set_title('Learned Task Precisions (1/σ²)')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Precision')
    ax3.legend()
    ax3.grid(True)
    ax3.set_yscale('log')
    
    ax4.plot(epochs_range, history['train_vol_loss'], 'b-', label='Train Vol')
    ax4.plot(epochs_range, history['val_vol_loss'], 'r-', label='Val Vol')
    ax4.set_title('Volatility Task Loss')
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Vol Loss')
    ax4.legend()
    ax4.grid(True)
    
    plt.tight_layout()
    plt.savefig('improved_multitask_training.png', dpi=150, bbox_inches='tight')
    print("Saved training plots to 'improved_multitask_training.png'")
    
    print(f"\n📊 Final Results:")
    print(f"Best main correlation: {best_main_corr:.4f}")
    print(f"Final vol correlation: {history['vol_correlation'][-1]:.4f}")
    print(f"Final main precision: {history['main_precision'][-1]:.3f}")
    print(f"Final vol precision: {history['vol_precision'][-1]:.3f}")
    
    print(f"\n🔧 Key Improvements Applied:")
    print(f"1. Gamma decay: 0.9983 → {config['gamma']:.3f} (less noise in targets)")
    print(f"2. Uncertainty weighting: Learned task balancing instead of fixed 0.2")
    print(f"3. Student-t df constraint: Prevents numerical instability")
    print(f"4. Extended training: 30 epochs for better convergence")
    
    return model, multitask_wrapper, history

if __name__ == "__main__":
    train_improved_multitask()